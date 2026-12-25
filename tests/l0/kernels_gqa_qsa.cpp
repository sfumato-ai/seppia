#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "l0_harness.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = 16;
constexpr int k_hkv = 2;
constexpr int k_d = attn::k_gqa_head_dim;
constexpr int k_qsa_hq = 4;
constexpr int k_qsa_d = attn::k_qsa_head_dim;
constexpr int k_qsa_r = attn::k_qsa_compress_ratio;
constexpr int k_qsa_rotary = 64;
constexpr float k_qsa_theta = 10000000.0f;
constexpr float k_qsa_eps = 1e-6f;
constexpr attn::GqaShape k_shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};

std::vector<double> cpu_gqa_ref(const std::vector<float>& q, const std::vector<float>& k,
                                const std::vector<float>& v, const std::vector<float>* gate,
                                int gate_hs, int gate_rs, int tokens, int pos0,
                                const std::vector<std::vector<int>>* sparse_keys = nullptr) {
    const int gqa = k_hq / k_hkv;
    const double scale = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::vector<double> out(static_cast<std::size_t>(tokens) * k_hq * k_d, 0.0);
    for (int ti = 0; ti < tokens; ++ti) {
        const int ctx = pos0 + ti + 1;
        std::vector<int> keys;
        if (sparse_keys != nullptr) {
            keys = (*sparse_keys)[static_cast<std::size_t>(ti)];
        } else {
            keys.resize(static_cast<std::size_t>(ctx));
            std::iota(keys.begin(), keys.end(), 0);
        }
        for (int hq = 0; hq < k_hq; ++hq) {
            const int g = hq / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(ti) * k_hq + hq) * k_d;
            double mx = -1e300;
            std::vector<double> logits(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                const std::size_t k_off = (static_cast<std::size_t>(keys[j]) * k_hkv + g) * k_d;
                double dot = 0.0;
                for (int d = 0; d < k_d; ++d) dot += static_cast<double>(q[q_off + d]) * k[k_off + d];
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            std::vector<double> probs(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) { probs[j] = std::exp(logits[j] - mx); l += probs[j]; }
            const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
            for (int d = 0; d < k_d; ++d) {
                double acc = 0.0;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    acc += probs[j] * v[(static_cast<std::size_t>(keys[j]) * k_hkv + g) * k_d + d];
                }
                double val = acc * inv_l;
                if (gate != nullptr) {
                    val *= sigmoid_f64((*gate)[static_cast<std::size_t>(ti) * gate_rs +
                                               static_cast<std::size_t>(hq) * gate_hs + d]);
                }
                out[q_off + d] = val;
            }
        }
    }
    return out;
}

struct SealBuffers {
    DeviceArray<uint8_t> k_cache, v_cache, aux_cache;
    DeviceArray<uint16_t> k_sink, v_sink, k_win, v_win;
    SealBuffers(kv::Format fmt, int max_tokens) {
        const std::size_t nb = kv::blocks(fmt, max_tokens);
        k_cache = DeviceArray<uint8_t>::zeroed(nb * k_hkv * attn::gqa_seal_k_block_bytes(fmt, k_d));
        v_cache = DeviceArray<uint8_t>::zeroed(nb * k_hkv * attn::gqa_seal_v_block_bytes(fmt, k_d));
        aux_cache = DeviceArray<uint8_t>::zeroed(nb * k_hkv * attn::gqa_seal_aux_block_bytes(k_d));
        const std::size_t se = attn::gqa_seal_sink_bytes(k_hkv, k_d) / 2;
        const std::size_t we = attn::gqa_seal_win_bytes(k_hkv, k_d) / 2;
        k_sink = DeviceArray<uint16_t>::zeroed(se); v_sink = DeviceArray<uint16_t>::zeroed(se);
        k_win = DeviceArray<uint16_t>::zeroed(we);  v_win = DeviceArray<uint16_t>::zeroed(we);
    }
    void bind_step(attn::GqaSealStep& st, int slot) noexcept {
        st.k_cache[slot] = k_cache.get(); st.v_cache[slot] = v_cache.get();
        st.aux_cache[slot] = aux_cache.get(); st.k_win[slot] = k_win.get(); st.v_win[slot] = v_win.get();
    }
};

struct PackedKv {
    DeviceArray<uint16_t> k_bf16, v_bf16;
    DeviceArray<uint8_t> k_fp8, v_fp8, aux_i8;
    std::unique_ptr<SealBuffers> seal;
    void* k_cache = nullptr; void* v_cache = nullptr; void* aux_cache = nullptr;
    void* k_sink = nullptr;  void* v_sink = nullptr;  void* k_win = nullptr; void* v_win = nullptr;

    PackedKv(kv::Format fmt, int max_tokens) {
        const std::size_t elems = static_cast<std::size_t>(max_tokens) * k_hkv * k_d;
        if (fmt == kv::Format::bf16) {
            k_bf16 = DeviceArray<uint16_t>::zeroed(elems); v_bf16 = DeviceArray<uint16_t>::zeroed(elems);
            k_cache = k_bf16.get(); v_cache = v_bf16.get();
        } else if (fmt == kv::Format::fp8 || fmt == kv::Format::int8) {
            k_fp8 = DeviceArray<uint8_t>::zeroed(elems); v_fp8 = DeviceArray<uint8_t>::zeroed(elems);
            aux_i8 = DeviceArray<uint8_t>::zeroed(attn::gqa_aux_bytes(fmt, max_tokens, k_hkv, k_d));
            k_cache = k_fp8.get(); v_cache = v_fp8.get(); aux_cache = aux_i8.get();
        } else {
            seal = std::make_unique<SealBuffers>(fmt, max_tokens);
            k_cache = seal->k_cache.get(); v_cache = seal->v_cache.get(); aux_cache = seal->aux_cache.get();
            k_sink = seal->k_sink.get();   v_sink = seal->v_sink.get();
            k_win = seal->k_win.get();     v_win = seal->v_win.get();
        }
    }

    template <class T>
    void bind(T& args) const noexcept {
        args.k_cache = k_cache; args.v_cache = v_cache; args.aux_cache = aux_cache;
        args.k_sink = k_sink;   args.v_sink = v_sink;   args.k_win = k_win; args.v_win = v_win;
    }

    void pack(const GpuContext& gpu, kv::Format fmt, const uint16_t* k, const uint16_t* v,
              int tokens, int pos0 = 0, const int64_t* pos_dev = nullptr) const {
        attn::GqaPackKv p{};
        p.format = fmt; p.k = k; p.v = v; p.tokens = tokens; p.pos0 = pos0; p.pos_dev = pos_dev; p.shape = k_shape;
        bind(p);
        attn::gqa_pack_kv(p, gpu.stream.get());
    }

    void seal_step_1(const GpuContext& gpu, kv::Format fmt, const int64_t* pos_dev, int m) const {
        attn::GqaSealStep st{};
        st.format = fmt; st.pos = pos_dev; st.m = m; st.layers = 1; st.shape = k_shape;
        seal->bind_step(st, 0);
        attn::gqa_seal_step(st, gpu.stream.get());
    }
};

attn::QsaIndexAppend make_qsa_append(const uint16_t* k_raw, const float* norm_w, int ratio, int tokens,
                                     int pos0, const int64_t* pos_dev, float* tail, uint8_t* pool,
                                     bool save_tail = true) {
    attn::QsaIndexAppend a{};
    a.k_raw = k_raw; a.k_norm_weight = norm_w; a.norm_eps = k_qsa_eps; a.rotary_dim = k_qsa_rotary;
    a.rope_theta = k_qsa_theta; a.head_dim = k_qsa_d; a.compress_ratio = ratio; a.tokens = tokens;
    a.pos0 = pos0; a.pos_dev = pos_dev; a.k_raw_tail = tail; a.k_pool_fp8 = pool; a.save_tail = save_tail;
    return a;
}

attn::QsaIndexSelect make_qsa_select(const uint16_t* q_idx, const uint8_t* pool, int m, int ratio, int budget,
                                     int pos0, const int64_t* pos_dev, int max_blocks, void* ws, std::size_t ws_b,
                                     int32_t* sel, int32_t* cnt = nullptr, bool sort = true) {
    attn::QsaIndexSelect s{};
    s.q_idx = q_idx; s.k_pool_fp8 = pool; s.m = m; s.q_heads = k_qsa_hq; s.head_dim = k_qsa_d;
    s.compress_ratio = ratio; s.budget_tokens = budget; s.pos0 = pos0; s.pos_dev = pos_dev;
    s.max_blocks = max_blocks; s.scratch = ws; s.scratch_bytes = ws_b;
    s.selected_blocks = sel; s.selected_counts = cnt; s.sort_output = sort;
    return s;
}

void quantize_fp8_ref(kv::Format fmt, std::vector<float>& k_ref, std::vector<float>& v_ref,
                      int head_dim = k_d) {
    if (fmt != kv::Format::fp8) return;
    auto quant_heads = [head_dim](std::vector<float>& buf) {
        const std::size_t n_heads = buf.size() / static_cast<std::size_t>(head_dim);
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t base = h * static_cast<std::size_t>(head_dim);
            float amax = 0.0f;
            for (int d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(buf[base + d]));
            const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv = (sc > 1e-37f) ? (1.0f / sc) : 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                buf[base + d] = fp8_e4m3_to_f32(f32_to_e4m3(buf[base + d] * inv)) * sc;
            }
        }
    };
    quant_heads(k_ref);
    quant_heads(v_ref);
}

void check_gqa_accuracy(kv::Format fmt, double rel, double cos) {
    if (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 || fmt == kv::Format::int8) {
        SEPPIA_TEST_CHECK(rel < 1e-2 && cos > 0.9999);
    } else if (fmt == kv::Format::seal3) {
        SEPPIA_TEST_CHECK(rel < 0.12 && cos > 0.99);
    } else {
        SEPPIA_TEST_CHECK(rel < 0.25 && cos > 0.96);
    }
}

std::vector<std::pair<double, int>> score_qsa_row(const std::vector<float>& q_idx,
                                                  const std::vector<std::array<double, k_qsa_d>>& pool,
                                                  int mi, int n_vis, int dim_limit = k_qsa_d) {
    const double inv_s = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
    std::vector<std::pair<double, int>> scored;
    scored.reserve(static_cast<std::size_t>(n_vis));
    for (int b = 0; b < n_vis; ++b) {
        double total = 0.0;
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            double dot = 0.0;
            for (int d = 0; d < dim_limit; ++d) dot += static_cast<double>(q_idx[q_off + d]) * pool[b][d];
            if (dot > 0.0) total += dot;
        }
        scored.emplace_back(total * inv_s, b);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    return scored;
}

void verify_qsa_topk_row(const std::vector<float>& q_idx, const std::vector<std::array<double, k_qsa_d>>& pool,
                         int mi, int n_vis, const int32_t* got_row, int k_expect, bool check_bounds) {
    const auto scored = score_qsa_row(q_idx, pool, mi, n_vis);
    int exact = 0;
    for (int i = 0; i < k_expect; ++i) {
        if (check_bounds) SEPPIA_TEST_CHECK(got_row[i] >= 0 && got_row[i] < n_vis);
        if (got_row[i] == scored[i].second) ++exact;
    }
    SEPPIA_TEST_CHECK(exact >= k_expect - 2);
}

void check_pool_and_tail_exact(const DeviceArray<uint8_t>& p_def, const DeviceArray<uint8_t>& p_ref,
                               const DeviceArray<float>& t_def, const DeviceArray<float>& t_ref,
                               int64_t pos, int ratio) {
    const auto pd = p_def.download(), pr = p_ref.download();
    const int n_blocks = static_cast<int>(pos / ratio);
    for (int i = 0; i < n_blocks * k_qsa_d; ++i) SEPPIA_TEST_EQ(pd[i], pr[i]);
    const auto td = t_def.download(), tr = t_ref.download();
    const int tail_valid = static_cast<int>(pos % ratio);
    for (int i = 0; i < tail_valid * k_qsa_d; ++i) SEPPIA_TEST_EQ(td[i], tr[i]);
}

void test_gqa_dense_format(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                           bool with_gate, bool interleaved_gate, bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_pre = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hq * k_d, 0.5);
    const int gate_hs = interleaved_gate ? (2 * k_d) : k_d, gate_rs = k_hq * gate_hs;
    const auto gate_buf = with_gate ? randn_bf16(rng, static_cast<std::size_t>(total_ctx) * gate_rs, 1.0)
                                    : std::vector<float>{};

    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_pre)),
        d_gate(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{}),
        d_out_pre(static_cast<std::size_t>(total_ctx) * k_hq * k_d),
        d_out_dec(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx);
    if (kv::is_sealed(fmt) && use_pos_dev && total_ctx > 400) {
        const int pre_n = total_ctx - 24;
        kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), pre_n);
        DeviceArray<int64_t> d_pos(1);
        for (int p = pre_n; p < total_ctx; p += m_decode) {
            const int step = std::min(m_decode, total_ctx - p);
            d_pos.upload(std::vector<int64_t>{p});
            kv_buf.pack(gpu, fmt, d_k.get() + static_cast<std::size_t>(p) * k_hkv * k_d,
                        d_v.get() + static_cast<std::size_t>(p) * k_hkv * k_d, step, 0, d_pos.get());
            kv_buf.seal_step_1(gpu, fmt, d_pos.get(), step);
            gpu.sync();
        }
    } else {
        kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), total_ctx);
    }

    const int prefill_tail = std::min(total_ctx, 32), prefill_pos0 = total_ctx - prefill_tail;
    attn::GqaPrefill pre{};
    pre.q = d_q.get() + static_cast<std::size_t>(prefill_pos0) * k_hq * k_d;
    pre.gate = with_gate ? (d_gate.get() + static_cast<std::size_t>(prefill_pos0) * gate_rs + (interleaved_gate ? k_d : 0)) : nullptr;
    pre.gate_head_stride = with_gate ? gate_hs : 0; pre.gate_row_stride = with_gate ? gate_rs : 0;
    pre.format = fmt; kv_buf.bind(pre); pre.tokens = prefill_tail; pre.pos0 = prefill_pos0;
    pre.kv_len = total_ctx; pre.out = d_out_pre.get(); pre.shape = k_shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_dec_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t sb = attn::gqa_decode_scratch_bytes(m_decode, k_shape);
    DeviceArray<uint8_t> d_sc(sb);
    attn::GqaDecode dec{};
    dec.q = d_q.get() + static_cast<std::size_t>(dec_pos0) * k_hq * k_d;
    dec.gate = with_gate ? (d_gate.get() + static_cast<std::size_t>(dec_pos0) * gate_rs + (interleaved_gate ? k_d : 0)) : nullptr;
    dec.gate_head_stride = with_gate ? gate_hs : 0; dec.gate_row_stride = with_gate ? gate_rs : 0;
    dec.m = m_decode; dec.format = fmt; kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0; dec.pos_dev = use_pos_dev ? d_dec_pos.get() : nullptr;
    dec.max_ctx_tokens = total_ctx; dec.scratch = d_sc.get(); dec.scratch_bytes = sb;
    dec.out = d_out_dec.get(); dec.shape = k_shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_all, v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    std::vector<float> q_slice(q_pre.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * k_hq * k_d, q_pre.end());
    std::vector<float> g_slice;
    if (with_gate) {
        g_slice.assign(gate_buf.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * gate_rs + (interleaved_gate ? k_d : 0),
                       gate_buf.end());
    }
    const auto ref_pre = cpu_gqa_ref(q_slice, k_ref, v_ref, with_gate ? &g_slice : nullptr, gate_hs, gate_rs, prefill_tail, prefill_pos0);
    auto got_pre = bf16_download(d_out_pre);
    got_pre.resize(ref_pre.size());
    const auto got_dec = bf16_download(d_out_dec);
    const std::vector<double> ref_dec(ref_pre.begin() + static_cast<std::ptrdiff_t>(prefill_tail - m_decode) * k_hq * k_d, ref_pre.end());

    const double pre_rel = rel_l2(got_pre, ref_pre), pre_cos = cosine(got_pre, ref_pre);
    const double dec_rel = rel_l2(got_dec, ref_dec), dec_cos = cosine(got_dec, ref_dec);
    check_gqa_accuracy(fmt, pre_rel, pre_cos);
    check_gqa_accuracy(fmt, dec_rel, dec_cos);
    std::printf("  gqa_%s ctx=%d m=%d gate=%d/%d pos_dev=%d: pre_rel=%.5f dec_rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, with_gate ? 1 : 0,
                interleaved_gate ? 2 : 1, use_pos_dev ? 1 : 0, pre_rel, dec_rel, dec_cos);
}

void test_qsa_indexer_and_sparse_decode(const GpuContext& gpu, kv::Format fmt, int m_decode,
                                        int ctx_len, int budget, uint64_t seed) {
    Rng rng(seed);
    const int top_blocks = budget / k_qsa_r, max_blocks = (ctx_len + k_qsa_r - 1) / k_qsa_r;
    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_qsa_hq * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx(to_bf16(k_idx_raw)), d_q_idx(to_bf16(q_idx));
    DeviceArray<float> d_nw(k_norm_w), d_tail(k_qsa_r * k_qsa_d);
    DeviceArray<uint8_t> d_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    const int c0 = std::min(317, std::max(1, ctx_len - 10));
    int cur_pos = 0;
    for (int c : {c0, 1, 1, 7, ctx_len - c0 - 9}) {
        attn::qsa_index_append(make_qsa_append(d_k_idx.get() + static_cast<std::size_t>(cur_pos) * k_qsa_d,
                                               d_nw.get(), k_qsa_r, c, cur_pos, nullptr, d_tail.get(), d_pool.get()),
                               gpu.stream.get());
        cur_pos += c;
    }
    SEPPIA_TEST_EQ(cur_pos, ctx_len);

    const int dec_pos0 = ctx_len - m_decode;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t sel_sb = attn::qsa_index_select_scratch_bytes(m_decode, max_blocks);
    DeviceArray<uint8_t> d_sel_sc(sel_sb);
    DeviceArray<int32_t> d_sel_blk(m_decode * top_blocks), d_sel_cnt(m_decode);
    attn::qsa_index_select(make_qsa_select(d_q_idx.get(), d_pool.get(), m_decode, k_qsa_r, budget, 0,
                                           d_pos.get(), max_blocks, d_sel_sc.get(), sel_sb, d_sel_blk.get(),
                                           d_sel_cnt.get()),
                           gpu.stream.get());
    gpu.sync();

    const auto got_pool = d_pool.download();
    const auto got_cnt = d_sel_cnt.download();
    const auto got_blk = d_sel_blk.download();
    const int full_blocks = ctx_len / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> ref_pool(full_blocks);
    double max_pool_diff = 0.0;
    for (int b = 0; b < full_blocks; ++b) {
        std::array<double, k_qsa_d> mu{};
        for (int i = 0; i < k_qsa_r; ++i) {
            const std::size_t off = static_cast<std::size_t>(b * k_qsa_r + i) * k_qsa_d;
            for (int d = 0; d < k_qsa_d; ++d) mu[d] += k_idx_raw[off + d];
        }
        double ss = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) { mu[d] /= k_qsa_r; ss += mu[d] * mu[d]; }
        const double rs = 1.0 / std::sqrt(ss / k_qsa_d + k_qsa_eps);
        for (int d = 0; d < k_qsa_d; ++d) mu[d] *= rs * k_norm_w[d];
        const int hr = k_qsa_rotary / 2;
        for (int p = 0; p < hr; ++p) {
            const double ang = static_cast<double>(b * k_qsa_r) * std::pow(k_qsa_theta, -2.0 * p / k_qsa_rotary);
            const double c = std::cos(ang), s = std::sin(ang), x0 = mu[p], x1 = mu[p + hr];
            mu[p] = x0 * c - x1 * s; mu[p + hr] = x0 * s + x1 * c;
        }
        for (int d = 0; d < k_qsa_d; ++d) {
            const double gv = fp8_e4m3_to_f32(got_pool[static_cast<std::size_t>(b) * k_qsa_d + d]);
            const double ev = fp8_e4m3_to_f32(f32_to_e4m3(static_cast<float>(mu[d])));
            max_pool_diff = std::max(max_pool_diff, std::abs(gv - ev));
            ref_pool[b][d] = gv;
        }
    }
    SEPPIA_TEST_CHECK(max_pool_diff < 1e-2);

    std::vector<std::vector<int>> sparse_keys(m_decode);
    for (int mi = 0; mi < m_decode; ++mi) {
        const int ctx_mi = dec_pos0 + mi + 1, n_vis = ctx_mi / k_qsa_r, k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);
        const int32_t* row = got_blk.data() + static_cast<std::size_t>(mi) * top_blocks;
        verify_qsa_topk_row(q_idx, ref_pool, mi, n_vis, row, k_exp, true);
        for (int i = 0; i < k_exp; ++i)
            for (int r = 0; r < k_qsa_r; ++r) sparse_keys[mi].push_back(row[i] * k_qsa_r + r);
        for (int i = k_exp; i < top_blocks; ++i) SEPPIA_TEST_EQ(row[i], -1);
        for (int t = n_vis * k_qsa_r; t < ctx_mi; ++t) sparse_keys[mi].push_back(t);
    }

    const auto k_all = randn_bf16(rng, ctx_len * k_hkv * k_d, 0.5), v_all = randn_bf16(rng, ctx_len * k_hkv * k_d, 0.5),
               q_dec = randn_bf16(rng, m_decode * k_hq * k_d, 0.5), g_dec = randn_bf16(rng, m_decode * k_hq * k_d, 1.0);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_dec)), d_g(to_bf16(g_dec)),
        d_out(m_decode * k_hq * k_d);
    PackedKv kv_buf(fmt, ctx_len);
    kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), ctx_len);
    const std::size_t sb = attn::gqa_decode_scratch_bytes(m_decode, k_shape);
    DeviceArray<uint8_t> d_sc(sb);
    attn::GqaDecode dec{};
    dec.q = d_q.get(); dec.gate = d_g.get(); dec.m = m_decode; dec.format = fmt; kv_buf.bind(dec);
    dec.pos_dev = d_pos.get(); dec.max_ctx_tokens = ctx_len; dec.selected_blocks = d_sel_blk.get();
    dec.top_blocks = top_blocks; dec.compress_ratio = k_qsa_r; dec.budget_tokens = budget;
    dec.scratch = d_sc.get(); dec.scratch_bytes = sb; dec.out = d_out.get(); dec.shape = k_shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_all, v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    const auto ref = cpu_gqa_ref(q_dec, k_ref, v_ref, &g_dec, k_d, k_hq * k_d, m_decode, dec_pos0, &sparse_keys);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref), cos = cosine(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  qsa_sparse_%s ctx=%d budget=%d m=%d: pool_diff=%.5f rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), ctx_len, budget, m_decode, max_pool_diff, rel, cos);
}

void test_qsa_tc_and_sparse_prefill(const GpuContext& gpu, kv::Format fmt, int total_ctx,
                                    int pos0, int budget, bool with_gate, uint64_t seed) {
    Rng rng(seed);
    const int tokens = total_ctx - pos0, top_blocks = budget / k_qsa_r, max_blocks = (total_ctx + k_qsa_r - 1) / k_qsa_r;
    const auto q_idx = randn_bf16(rng, tokens * k_qsa_hq * k_qsa_d, 0.7);
    DeviceArray<uint16_t> d_k_idx(to_bf16(randn_bf16(rng, total_ctx * k_qsa_d, 0.7))), d_q_idx(to_bf16(q_idx));
    DeviceArray<float> d_nw(randn(rng, k_qsa_d, 0.25, 1.0)), d_tail(k_qsa_r * k_qsa_d);
    DeviceArray<uint8_t> d_pool(max_blocks * k_qsa_d);
    attn::qsa_index_append(make_qsa_append(d_k_idx.get(), d_nw.get(), k_qsa_r, total_ctx, 0, nullptr,
                                           d_tail.get(), d_pool.get()),
                           gpu.stream.get());

    const std::size_t sel_sb = attn::qsa_index_select_scratch_bytes(tokens, max_blocks);
    DeviceArray<uint8_t> d_sel_sc(sel_sb);
    DeviceArray<int32_t> d_sel_blk(tokens * top_blocks), d_sel_cnt(tokens);
    attn::qsa_index_select(make_qsa_select(d_q_idx.get(), d_pool.get(), tokens, k_qsa_r, budget, pos0, nullptr,
                                           max_blocks, d_sel_sc.get(), sel_sb, d_sel_blk.get(), d_sel_cnt.get()),
                           gpu.stream.get());
    gpu.sync();

    const auto got_pool = d_pool.download();
    const auto got_cnt = d_sel_cnt.download();
    const auto got_blk = d_sel_blk.download();
    const int full_blocks = total_ctx / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> pool_f64(full_blocks);
    for (int b = 0; b < full_blocks; ++b)
        for (int d = 0; d < k_qsa_d; ++d) pool_f64[b][d] = fp8_e4m3_to_f32(got_pool[b * k_qsa_d + d]);

    std::vector<std::vector<int>> sparse_keys(tokens);
    for (int mi = 0; mi < tokens; ++mi) {
        const int ctx_mi = pos0 + mi + 1, n_vis = ctx_mi / k_qsa_r, k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);
        const int32_t* row = got_blk.data() + static_cast<std::size_t>(mi) * top_blocks;
        if (mi < 4 || mi == tokens - 1 || mi == tokens / 2) verify_qsa_topk_row(q_idx, pool_f64, mi, n_vis, row, k_exp, false);
        if (ctx_mi <= budget) {
            sparse_keys[mi].resize(ctx_mi);
            std::iota(sparse_keys[mi].begin(), sparse_keys[mi].end(), 0);
        } else {
            for (int i = 0; i < top_blocks; ++i) {
                SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                for (int r = 0; r < k_qsa_r; ++r) sparse_keys[mi].push_back(row[i] * k_qsa_r + r);
            }
            for (int t = n_vis * k_qsa_r; t < ctx_mi; ++t) sparse_keys[mi].push_back(t);
        }
    }

    const auto k_all = randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5), v_all = randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5),
               q_pre = randn_bf16(rng, tokens * k_hq * k_d, 0.5), g_pre = randn_bf16(rng, tokens * k_hq * k_d, 1.0);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_pre)), d_g(to_bf16(g_pre)),
        d_out(tokens * k_hq * k_d);
    PackedKv kv_buf(fmt, total_ctx);
    kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), total_ctx);

    attn::GqaPrefill pre{};
    pre.q = d_q.get(); pre.gate = with_gate ? d_g.get() : nullptr; pre.format = fmt; kv_buf.bind(pre);
    pre.tokens = tokens; pre.pos0 = pos0; pre.kv_len = total_ctx; pre.selected_blocks = d_sel_blk.get();
    pre.top_blocks = top_blocks; pre.compress_ratio = k_qsa_r; pre.budget_tokens = budget;
    pre.out = d_out.get(); pre.shape = k_shape;
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_all, v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    const auto ref = cpu_gqa_ref(q_pre, k_ref, v_ref, with_gate ? &g_pre : nullptr, k_d, k_hq * k_d, tokens, pos0, &sparse_keys);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref), cos = cosine(got, ref);
    std::printf("  gqa_sparse_pre_%s ctx=%d pos0=%d T=%d budget=%d gate=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, pos0, tokens, budget, with_gate ? 1 : 0, rel, cos);
    if (fmt == kv::Format::fp8) {
        SEPPIA_TEST_CHECK(rel < 0.035 && cos > 0.999);
    } else {
        check_gqa_accuracy(fmt, rel, cos);
    }
}

void check_sparse_prefill_vs_decode(const GpuContext& gpu, kv::Format fmt, int total_ctx, int pos0,
                                    int budget, const std::vector<int32_t>& sel_blocks, const char* label, Rng& rng) {
    const int tokens = total_ctx - pos0, top_blocks = budget / k_qsa_r;
    DeviceArray<uint16_t> d_k(to_bf16(randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5))),
        d_v(to_bf16(randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5))),
        d_q(to_bf16(randn_bf16(rng, tokens * k_hq * k_d, 0.5))),
        d_g(to_bf16(randn_bf16(rng, tokens * k_hq * k_d, 0.8))),
        d_out_pre(tokens * k_hq * k_d), d_out_dec(tokens * k_hq * k_d), d_out_rerun(tokens * k_hq * k_d),
        d_out_pos_dev(tokens * k_hq * k_d), d_out_pos_dev_rerun(tokens * k_hq * k_d);
    DeviceArray<int32_t> d_sel(sel_blocks);
    PackedKv kv_buf(fmt, total_ctx);
    kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), total_ctx);

    attn::GqaPrefill pre{};
    pre.q = d_q.get(); pre.gate = d_g.get(); pre.format = fmt; kv_buf.bind(pre);
    pre.tokens = tokens; pre.pos0 = pos0; pre.kv_len = total_ctx; pre.selected_blocks = d_sel.get();
    pre.top_blocks = top_blocks; pre.compress_ratio = k_qsa_r; pre.budget_tokens = budget;
    pre.out = d_out_pre.get(); pre.shape = k_shape;
    attn::gqa_prefill(pre, gpu.stream.get());
    pre.out = d_out_rerun.get();
    attn::gqa_prefill(pre, gpu.stream.get());
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
    if (pos0 >= budget) {
        pre.pos0 = 0; pre.pos_dev = d_pos.get();
        pre.out = d_out_pos_dev.get();
        attn::gqa_prefill(pre, gpu.stream.get());
        pre.out = d_out_pos_dev_rerun.get();
        attn::gqa_prefill(pre, gpu.stream.get());
    }

    const std::size_t dec_ws = attn::gqa_decode_scratch_bytes(8, k_shape);
    DeviceArray<uint8_t> d_ws(dec_ws);
    for (int off = 0; off < tokens; off += 8) {
        const int cur_m = std::min(8, tokens - off);
        attn::GqaDecode dec{};
        dec.q = d_q.get() + static_cast<std::size_t>(off) * k_hq * k_d;
        dec.gate = d_g.get() + static_cast<std::size_t>(off) * k_hq * k_d;
        dec.m = cur_m; dec.format = fmt; kv_buf.bind(dec); dec.pos0 = pos0 + off; dec.max_ctx_tokens = total_ctx;
        if (pos0 + off >= budget) {
            dec.selected_blocks = d_sel.get() + static_cast<std::size_t>(off) * top_blocks;
            dec.top_blocks = top_blocks; dec.compress_ratio = k_qsa_r;
        }
        dec.scratch = d_ws.get(); dec.scratch_bytes = dec_ws;
        dec.out = d_out_dec.get() + static_cast<std::size_t>(off) * k_hq * k_d; dec.shape = k_shape;
        attn::gqa_decode(dec, gpu.stream.get());
    }
    gpu.sync();
    const auto got_pre = bf16_download(d_out_pre), got_dec = bf16_download(d_out_dec);
    const std::vector<double> ref_dec(got_dec.begin(), got_dec.end());
    const double rel = rel_l2(got_pre, ref_dec), cos = cosine(got_pre, ref_dec);
    std::printf("  %s_%s ctx=%d pos0=%d: pre_vs_dec rel=%.5f cos=%.6f\n", label,
                std::string(kv::name_of(fmt)).c_str(), total_ctx, pos0, rel, cos);
    const double max_rel = (fmt == kv::Format::fp8) ? 0.035 : 1e-2;
    SEPPIA_TEST_CHECK(bf16_download(d_out_rerun) == got_pre);
    if (pos0 >= budget) {
        const auto got_pos_dev = bf16_download(d_out_pos_dev);
        const double rel_pos_dev = rel_l2(got_pos_dev, ref_dec);
        std::printf("    pos_dev: pre_vs_dec rel=%.5f\n", rel_pos_dev);
        SEPPIA_TEST_CHECK(bf16_download(d_out_pos_dev_rerun) == got_pos_dev);
        SEPPIA_TEST_CHECK(rel_pos_dev < max_rel);
    }
    SEPPIA_TEST_CHECK(rel < max_rel && cos > (fmt == kv::Format::fp8 ? 0.999 : 0.9999));
}

void test_gqa_seal_long_sparse_unpack(const GpuContext& gpu, kv::Format fmt, int total_ctx, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_tokens = 32, k_budget = 256, k_tb = k_budget / k_qsa_r;
    const int pos0 = total_ctx - k_tokens, n_vis = pos0 / k_qsa_r;
    std::vector<int32_t> sel(k_tokens * k_tb);
    for (int ti = 0; ti < k_tokens; ++ti)
        for (int b = 0; b < k_tb; ++b)
            sel[ti * k_tb + b] = (b < 8) ? b : static_cast<int>((b * 61 + (ti / 4) * 17 + (ti & 3) * 5) % n_vis);
    check_sparse_prefill_vs_decode(gpu, fmt, total_ctx, pos0, k_budget, sel, "gqa_seal_long_unpack", rng);
}

void test_gqa_sparse_prod_budget(const GpuContext& gpu, kv::Format fmt, int total_ctx, int pos0,
                                 bool disjoint_4q, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_budget = 2048, k_tb = k_budget / k_qsa_r;
    const int tokens = total_ctx - pos0;
    std::vector<int32_t> sel(static_cast<std::size_t>(tokens) * k_tb, -1);
    for (int t = 0; t < tokens; ++t) {
        const int n_pool = (pos0 + t + 1) / k_qsa_r, stride = disjoint_4q ? 4 : 1, phase = disjoint_4q ? (t & 3) : 0;
        for (int bi = 0; bi < k_tb; ++bi) {
            const int blk = bi * stride + phase;
            if (blk < n_pool) sel[static_cast<std::size_t>(t) * k_tb + bi] = blk;
        }
    }
    check_sparse_prefill_vs_decode(gpu, fmt, total_ctx, pos0, k_budget, sel,
                                   disjoint_4q ? "gqa_sparse_prod_disj" : "gqa_sparse_prod", rng);
}

void test_gqa_sparse_overlap(const GpuContext& gpu, kv::Format fmt, int total_ctx, int pos0, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_budget = 2048, k_tb = k_budget / k_qsa_r;
    std::vector<int32_t> sel(static_cast<std::size_t>(total_ctx - pos0) * k_tb, -1);
    for (std::size_t row = 0; row < sel.size(); row += k_tb)
        for (int blk = 0, n = 0; blk < pos0 / k_qsa_r && n < k_tb; ++blk)
            if (rng.uniform() < 0.25) sel[row + n++] = blk;
    check_sparse_prefill_vs_decode(gpu, fmt, total_ctx, pos0, k_budget, sel, "gqa_sparse_overlap", rng);
}

void test_gqa_seal_step_multilayer(const GpuContext& gpu, kv::Format fmt, int layers, uint64_t seed) {
    SEPPIA_TEST_CHECK(layers > 16 && layers <= kv::k_max_full_visits);
    Rng rng(seed);
    const std::size_t win_elems = attn::gqa_seal_win_bytes(k_hkv, k_d) / 2;
    std::vector<SealBuffers> batched, single;
    batched.reserve(layers); single.reserve(layers);
    for (int l = 0; l < layers; ++l) {
        batched.emplace_back(fmt, 640); single.emplace_back(fmt, 640);
        const auto kw = to_bf16(randn_bf16(rng, win_elems, 0.5)), vw = to_bf16(randn_bf16(rng, win_elems, 0.5));
        batched.back().k_win.upload(kw); batched.back().v_win.upload(vw);
        single.back().k_win.upload(kw);  single.back().v_win.upload(vw);
    }
    DeviceArray<int64_t> d_pos(1);
    for (int64_t p0 : {int64_t{592}, int64_t{600}}) {
        d_pos.upload(std::vector<int64_t>{p0});
        attn::GqaSealStep sb{};
        sb.format = fmt; sb.pos = d_pos.get(); sb.m = 8; sb.layers = layers; sb.shape = k_shape;
        for (int l = 0; l < layers; ++l) batched[l].bind_step(sb, l);
        attn::gqa_seal_step(sb, gpu.stream.get());
        for (int l = 0; l < layers; ++l) {
            attn::GqaSealStep s1{};
            s1.format = fmt; s1.pos = d_pos.get(); s1.m = 8; s1.layers = 1; s1.shape = k_shape;
            single[l].bind_step(s1, 0);
            attn::gqa_seal_step(s1, gpu.stream.get());
        }
        gpu.sync();
    }
    for (int l = 0; l < layers; ++l) {
        const auto gk = batched[l].k_cache.download();
        SEPPIA_TEST_CHECK(std::any_of(gk.begin(), gk.end(), [](uint8_t b) { return b != 0; }));
        SEPPIA_TEST_CHECK(gk == single[l].k_cache.download() &&
                          batched[l].v_cache.download() == single[l].v_cache.download() &&
                          batched[l].aux_cache.download() == single[l].aux_cache.download());
    }
}

void test_gqa_seal_chunked_and_multiturn(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_c0 = 237, k_c1 = 363, k_dec = 17, k_c2 = 128, k_tot = k_c0 + k_c1 + k_dec + k_c2;
    const auto k_all = randn_bf16(rng, k_tot * k_hkv * k_d, 0.5), v_all = randn_bf16(rng, k_tot * k_hkv * k_d, 0.5),
               q_t2 = randn_bf16(rng, k_c2 * k_hq * k_d, 0.5);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_t2)),
        d_out_auto(k_c2 * k_hq * k_d), d_out_ws(k_c2 * k_hq * k_d);
    PackedKv kv_buf(fmt, k_tot);
    auto pack_chunk = [&](int pos0, int toks) {
        kv_buf.pack(gpu, fmt, d_k.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d,
                    d_v.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d, toks, pos0);
    };
    pack_chunk(0, k_c0);
    pack_chunk(k_c0, k_c1);
    DeviceArray<int64_t> d_pos(1);
    for (int p = k_c0 + k_c1; p < k_c0 + k_c1 + k_dec; ++p) {
        d_pos.upload(std::vector<int64_t>{p});
        kv_buf.pack(gpu, fmt, d_k.get() + static_cast<std::size_t>(p) * k_hkv * k_d,
                    d_v.get() + static_cast<std::size_t>(p) * k_hkv * k_d, 1, 0, d_pos.get());
        kv_buf.seal_step_1(gpu, fmt, d_pos.get(), 1);
        gpu.sync();
    }
    const int turn2_pos0 = k_c0 + k_c1 + k_dec;
    pack_chunk(turn2_pos0, k_c2);

    attn::GqaPrefill pre{};
    pre.q = d_q.get(); pre.format = fmt; kv_buf.bind(pre); pre.tokens = k_c2;
    pre.pos0 = turn2_pos0; pre.kv_len = k_tot; pre.out = d_out_auto.get(); pre.shape = k_shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, k_tot, k_shape);
    SEPPIA_TEST_CHECK(ws_b > 0);
    DeviceArray<uint8_t> d_ws(ws_b);
    pre.scratch = d_ws.get(); pre.scratch_bytes = ws_b; pre.out = d_out_ws.get();
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    SEPPIA_TEST_CHECK(d_out_auto.download() == d_out_ws.download());
    const auto ref = cpu_gqa_ref(q_t2, k_all, v_all, nullptr, k_d, k_hq * k_d, k_c2, turn2_pos0);
    const auto got = bf16_download(d_out_ws);
    const double rel = rel_l2(got, ref), cos = cosine(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_multiturn_%s ctx=%d: rel=%.5f cos=%.6f (auto==ws exact)\n",
                std::string(kv::name_of(fmt)).c_str(), k_tot, rel, cos);
}

void test_gqa_short_ctx_decode(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                               bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const auto k_all = randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5), v_all = randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5),
               q_dec = randn_bf16(rng, m_decode * k_hq * k_d, 0.5);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_dec)), d_out(m_decode * k_hq * k_d);
    PackedKv kv_buf(fmt, total_ctx);
    kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), total_ctx);
    const std::size_t sb = attn::gqa_decode_scratch_bytes(m_decode, k_shape);
    DeviceArray<uint8_t> d_sc(sb);
    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});
    attn::GqaDecode dec{};
    dec.q = d_q.get(); dec.m = m_decode; dec.format = fmt; kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0; dec.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
    dec.max_ctx_tokens = 32768; dec.scratch = d_sc.get(); dec.scratch_bytes = sb;
    dec.out = d_out.get(); dec.shape = k_shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_all, v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    const auto ref = cpu_gqa_ref(q_dec, k_ref, v_ref, nullptr, k_d, k_hq * k_d, m_decode, dec_pos0);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref), cos = cosine(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_short_dec_%s ctx=%d m=%d pos_dev=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, use_pos_dev ? 1 : 0, rel, cos);
}

template <class Fn>
double bench_ms(const GpuContext& gpu, Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    gpu.sync();
    cuda::Event ev0 = cuda::Event::create(0), ev1 = cuda::Event::create(0);
    ev0.record(gpu.stream.get());
    for (int i = 0; i < iters; ++i) fn();
    ev1.record(gpu.stream.get());
    cuda::sync_diagnostic(ev1);
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
    return static_cast<double>(ms) / iters;
}

void run_benchmarks(const GpuContext& gpu) {
    constexpr int k_budget = 2048, k_tb = k_budget / k_qsa_r;
    Rng rng(777);
    std::printf("BENCH kernels_gqa_qsa (head_dim=%d q=%d kv=%d budget=%d)\n", k_d, k_hq, k_hkv, k_budget);
    for (int T : {512, 2048, 4096}) {
        DeviceArray<uint16_t> d_q(to_bf16(randn_bf16(rng, T * k_hq * k_d, 0.5))),
            d_k(to_bf16(randn_bf16(rng, T * k_hkv * k_d, 0.5))),
            d_v(to_bf16(randn_bf16(rng, T * k_hkv * k_d, 0.5))),
            d_g(to_bf16(randn_bf16(rng, T * k_hq * k_d, 1.0))), d_out(T * k_hq * k_d);
        const int max_b = (T + k_qsa_r - 1) / k_qsa_r;
        DeviceArray<uint16_t> d_qi(to_bf16(randn_bf16(rng, T * k_qsa_hq * k_qsa_d, 0.7))),
            d_ki(to_bf16(randn_bf16(rng, T * k_qsa_d, 0.7)));
        DeviceArray<float> d_tail(k_qsa_r * k_qsa_d);
        DeviceArray<uint8_t> d_pool(max_b * k_qsa_d);
        DeviceArray<int32_t> d_sel(T * k_tb);
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(T, max_b);
        DeviceArray<uint8_t> d_ws(ws_b);
        attn::qsa_index_append(make_qsa_append(d_ki.get(), nullptr, k_qsa_r, T, 0, nullptr, d_tail.get(), d_pool.get()),
                               gpu.stream.get());

        const double qsa_full = bench_ms(gpu, [&] {
            attn::qsa_index_select(make_qsa_select(d_qi.get(), d_pool.get(), T, k_qsa_r, k_budget, 0, nullptr,
                                                   max_b, d_ws.get(), ws_b, d_sel.get()),
                                   gpu.stream.get());
        });
        const double qsa_s16 = bench_ms(gpu, [&] {
            for (int off = 0; off < T; off += 16) {
                attn::qsa_index_select(
                    make_qsa_select(d_qi.get() + static_cast<std::size_t>(off) * k_qsa_hq * k_qsa_d, d_pool.get(),
                                    std::min(16, T - off), k_qsa_r, k_budget, off, nullptr, max_b, d_ws.get(), ws_b,
                                    d_sel.get() + static_cast<std::size_t>(off) * k_tb),
                    gpu.stream.get());
            }
        });
        for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal2}) {
            PackedKv kv_buf(fmt, T);
            kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), T);
            const bool sp = T > k_budget;
            const double pm = bench_ms(gpu, [&] {
                attn::GqaPrefill pre{};
                pre.q = d_q.get(); pre.gate = d_g.get(); pre.format = fmt; kv_buf.bind(pre);
                pre.tokens = T; pre.kv_len = T; pre.selected_blocks = sp ? d_sel.get() : nullptr;
                pre.top_blocks = sp ? k_tb : 0; pre.compress_ratio = k_qsa_r; pre.budget_tokens = k_budget;
                pre.out = d_out.get(); pre.shape = k_shape;
                attn::gqa_prefill(pre, gpu.stream.get());
            });
            std::printf("  T=%4d %-5s (%s): gqa_prefill=%.3f ms\n", T, std::string(kv::name_of(fmt)).c_str(),
                        sp ? "sparse" : "dense ", pm);
        }
        const double qsa_full_u16 = bench_ms(gpu, [&] {
            attn::qsa_index_select(make_qsa_select(d_qi.get(), d_pool.get(), T, k_qsa_r, k_budget, 0, nullptr,
                                                   max_b, d_ws.get(), ws_b, d_sel.get(), nullptr, false),
                                   gpu.stream.get());
        });
        std::printf("  T=%4d qsa_select: full_m=%.3f ms  u16_unsorted=%.3f ms  slice16=%.3f ms\n",
                    T, qsa_full, qsa_full_u16, qsa_s16);
    }

    for (int ctx : {32768, 131072}) {
        constexpr int k_m = 2048;
        const int nb = ctx / k_qsa_r;
        std::vector<uint8_t> h_pool(static_cast<std::size_t>(nb) * k_qsa_d);
        uint64_t hst = 0x517CC1B727220A95ULL ^ static_cast<uint64_t>(ctx);
        for (uint8_t& byte : h_pool) {
            hst ^= hst >> 12; hst ^= hst << 25; hst ^= hst >> 27;
            byte = static_cast<uint8_t>((hst * 0x2545F4914F6CDD1DULL) >> 57) & 0x7Eu;
        }
        DeviceArray<uint8_t> d_pool(h_pool);
        DeviceArray<uint16_t> d_qi(to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.7)));
        const std::size_t ws_f32 = attn::qsa_index_select_scratch_bytes(k_m, nb);
        const std::size_t ws_u16 = static_cast<std::size_t>(k_m) * static_cast<std::size_t>((nb + 7) & ~7) * 2;
        DeviceArray<uint8_t> d_ws(ws_f32);
        DeviceArray<int32_t> d_sb(static_cast<std::size_t>(k_m) * k_tb);
        const double f32_ms = bench_ms(gpu, [&] {
            attn::qsa_index_select(make_qsa_select(d_qi.get(), d_pool.get(), k_m, k_qsa_r, k_budget, ctx - k_m,
                                                   nullptr, nb, d_ws.get(), ws_f32, d_sb.get(), nullptr, true),
                                   gpu.stream.get());
        }, 2, 5);
        const double u16_ms = bench_ms(gpu, [&] {
            attn::qsa_index_select(make_qsa_select(d_qi.get(), d_pool.get(), k_m, k_qsa_r, k_budget, ctx - k_m,
                                                   nullptr, nb, d_ws.get(), ws_u16, d_sb.get(), nullptr, false),
                                   gpu.stream.get());
        }, 2, 5);
        std::printf("  qsa_prefill ctx=%6d M=%d: f32_sorted=%.3f ms  u16_unsorted=%.3f ms (%.2fx)\n",
                    ctx, k_m, f32_ms, u16_ms, f32_ms / std::max(u16_ms, 1e-6));
    }

    constexpr int k_chunks = 4, k_chunk = 1024, k_tot = k_chunks * k_chunk;
    DeviceArray<uint16_t> d_k(to_bf16(randn_bf16(rng, k_tot * k_hkv * k_d, 0.5))),
        d_v(to_bf16(randn_bf16(rng, k_tot * k_hkv * k_d, 0.5)));
    PackedKv kv_buf(kv::Format::seal2, k_tot), bf16_buf(kv::Format::bf16, k_tot);
    const double pack_ms = bench_ms(gpu, [&] {
        for (int c = 0; c < k_chunks; ++c) {
            kv_buf.pack(gpu, kv::Format::seal2, d_k.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d,
                        d_v.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d, k_chunk, c * k_chunk);
        }
    });
    std::printf("  pack_kv seal2 4x1024 (1 layer): %.3f ms (10 layers est: %.2f ms)\n", pack_ms, pack_ms * 10.0);
    bf16_buf.pack(gpu, kv::Format::bf16, d_k.get(), d_v.get(), k_tot);

    for (kv::Format fmt : {kv::Format::seal2, kv::Format::bf16}) {
        const PackedKv& buf = (fmt == kv::Format::bf16) ? bf16_buf : kv_buf;
        for (int ctx : {128, 256, 2048}) {
            for (int m : {1, 8}) {
                DeviceArray<uint16_t> d_q(to_bf16(randn_bf16(rng, m * k_hq * k_d, 0.5))), d_o(m * k_hq * k_d);
                const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, k_shape);
                DeviceArray<uint8_t> d_sc(sc_b);
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
                auto make_dec = [&] {
                    attn::GqaDecode d{};
                    d.q = d_q.get(); d.m = m; d.format = fmt; buf.bind(d);
                    d.scratch = d_sc.get(); d.scratch_bytes = sc_b; d.out = d_o.get(); d.shape = k_shape;
                    return d;
                };
                const double dm = bench_ms(gpu, [&] {
                    auto d = make_dec(); d.pos_dev = d_pos.get(); d.max_ctx_tokens = 32768;
                    attn::gqa_decode(d, gpu.stream.get());
                });
                if (fmt == kv::Format::seal2) {
                    const double hm = bench_ms(gpu, [&] {
                        auto d = make_dec(); d.pos0 = ctx - m; attn::gqa_decode(d, gpu.stream.get());
                    });
                    std::printf("  gqa_decode seal2 ctx=%4d M=%d: pos_dev=%.4f ms (10L=%.3f ms) host=%.4f ms\n",
                                ctx, m, dm, dm * 10.0, hm);
                } else {
                    std::printf("  gqa_decode bf16  ctx=%4d M=%d: pos_dev=%.4f ms (10L=%.3f ms)\n", ctx, m, dm, dm * 10.0);
                }
            }
        }
    }

    std::vector<int32_t> h_sel(8 * k_tb);
    for (int mi = 0; mi < 8; ++mi)
        for (int bi = 0; bi < k_tb; ++bi) h_sel[mi * k_tb + bi] = (bi * 2) % (k_tot / k_qsa_r);
    DeviceArray<int32_t> d_sel(h_sel);
    for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal2}) {
        const PackedKv& buf = (fmt == kv::Format::bf16) ? bf16_buf : kv_buf;
        for (int m : {1, 8}) {
            DeviceArray<uint16_t> d_q(to_bf16(randn_bf16(rng, m * k_hq * k_d, 0.5))), d_o(m * k_hq * k_d);
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, k_shape);
            DeviceArray<uint8_t> d_sc(sc_b);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_tot - m});
            const double sm = bench_ms(gpu, [&] {
                attn::GqaDecode d{};
                d.q = d_q.get(); d.m = m; d.format = fmt; buf.bind(d); d.pos_dev = d_pos.get();
                d.max_ctx_tokens = 524288; d.selected_blocks = d_sel.get(); d.top_blocks = k_tb;
                d.compress_ratio = k_qsa_r; d.budget_tokens = k_budget;
                d.scratch = d_sc.get(); d.scratch_bytes = sc_b; d.out = d_o.get(); d.shape = k_shape;
                attn::gqa_decode(d, gpu.stream.get());
            });
            std::printf("  gqa_decode %-5s sparse(2048) M=%d: %.4f ms (10L=%.3f ms)\n",
                        std::string(kv::name_of(fmt)).c_str(), m, sm, sm * 10.0);
        }
    }

    for (int ctx : {229376, 524288}) {
        const int nb = ctx / k_qsa_r;
        std::vector<uint8_t> h_pool(static_cast<std::size_t>(nb) * k_qsa_d);
        uint64_t hst = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(ctx);
        for (uint8_t& byte : h_pool) {
            hst ^= hst >> 12; hst ^= hst << 25; hst ^= hst >> 27;
            byte = static_cast<uint8_t>((hst * 0x2545F4914F6CDD1DULL) >> 57) & 0x7Eu;
        }
        DeviceArray<uint8_t> d_pool(h_pool);
        for (int m : {1, 7, 8}) {
            DeviceArray<uint16_t> d_qi(to_bf16(randn_bf16(rng, m * k_qsa_hq * k_qsa_d, 0.7)));
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
            const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, nb);
            DeviceArray<uint8_t> d_ws(ws_b);
            DeviceArray<int32_t> d_sb(m * k_tb);
            const double im = bench_ms(gpu, [&] {
                attn::qsa_index_select(make_qsa_select(d_qi.get(), d_pool.get(), m, k_qsa_r, k_budget, 0,
                                                       d_pos.get(), nb, d_ws.get(), ws_b, d_sb.get()),
                                       gpu.stream.get());
            });
            std::printf("  qsa_select ctx=%6d M=%d: %.4f ms (10L=%.3f ms)\n", ctx, m, im, im * 10.0);
        }
    }
}

void test_qsa_persistent_grid_stride(const GpuContext& gpu, int m, int n_blocks, int budget, uint64_t seed) {
    Rng rng(seed);
    const int top_blocks = budget / k_qsa_r;
    const auto q_idx = randn_bf16(rng, m * k_qsa_hq * k_qsa_d, 0.7);
    const auto pool_f = randn_bf16(rng, static_cast<std::size_t>(n_blocks) * k_qsa_d, 0.7);
    std::vector<uint8_t> pool_fp8(pool_f.size());
    std::vector<std::array<double, k_qsa_d>> ref_pool(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        for (int d = 0; d < k_qsa_d; ++d) {
            const uint8_t enc = f32_to_e4m3(pool_f[static_cast<std::size_t>(b) * k_qsa_d + d]);
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d] = enc;
            ref_pool[b][d] = fp8_e4m3_to_f32(enc);
        }
    }
    const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_qsa_r - m;
    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
    DeviceArray<uint8_t> d_pool(pool_fp8);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel(m * top_blocks), d_cnt(m);
    attn::qsa_index_select(make_qsa_select(d_q.get(), d_pool.get(), m, k_qsa_r, budget, 0, d_pos.get(),
                                           n_blocks, d_ws.get(), ws_b, d_sel.get(), d_cnt.get()),
                           gpu.stream.get());
    gpu.sync();
    const auto got_sel = d_sel.download(), got_cnt = d_cnt.download();
    for (int mi = 0; mi < m; ++mi) {
        const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r), k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);
        verify_qsa_topk_row(q_idx, ref_pool, mi, n_vis, got_sel.data() + static_cast<std::size_t>(mi) * top_blocks, k_exp, true);
    }
    std::printf("  qsa_persistent_stride blocks=%d m=%d budget=%d: PASS\n", n_blocks, m, budget);
}

void test_qsa_fused_topk_exact(const GpuContext& gpu, const char* tag, int m, int n_blocks,
                               int top_blocks, int tie_mode, uint64_t seed, bool sort_output = true) {
    Rng rng(seed);
    std::vector<float> q_idx(static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d, 0.0f);
    for (int mi = 0; mi < m; ++mi) {
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            if (tie_mode == 0) {
                q_idx[off + h] = static_cast<float>(1 << (mi & 3));
                q_idx[off + 4 + ((mi + h) & 3)] = 0.5f;
            } else {
                q_idx[off] = 1.0f;
            }
        }
    }
    constexpr float k_e4m3[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                8.0f, 10.0f, 12.0f, 14.0f, 16.0f, 20.0f, 24.0f, 28.0f};
    std::vector<uint8_t> pool_fp8(static_cast<std::size_t>(n_blocks) * k_qsa_d, 0u);
    std::vector<std::array<double, k_qsa_d>> ref_pool(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        ref_pool[b].fill(0.0);
        if (tie_mode == 0) {
            for (int d = 0; d < 8; ++d) {
                const uint8_t enc = f32_to_e4m3(k_e4m3[rng.next() & 15u]);
                pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d] = enc;
                ref_pool[b][d] = fp8_e4m3_to_f32(enc);
            }
        } else if (tie_mode == 3) {
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d] = f32_to_e4m3(0.0f);
        } else {
            float v = 1.0f;
            if (tie_mode == 1 && (b % 199 == 7)) v = 4.0f;
            else if (tie_mode == 2) v = (b % 31 == 3 && b < 3100) ? 4.0f : (b < 1400 ? 2.0f : 0.5f);
            const uint8_t enc = f32_to_e4m3(v);
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d] = enc;
            ref_pool[b][0] = fp8_e4m3_to_f32(enc);
        }
    }
    const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_qsa_r - m;
    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
    DeviceArray<uint8_t> d_pool(pool_fp8);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * top_blocks), d_cnt(m);
    attn::qsa_index_select(make_qsa_select(d_q.get(), d_pool.get(), m, k_qsa_r, top_blocks * k_qsa_r, 0,
                                           d_pos.get(), n_blocks, d_ws.get(), ws_b, d_sel.get(), d_cnt.get(),
                                           sort_output),
                           gpu.stream.get());
    gpu.sync();
    const auto got_sel = d_sel.download(), got_cnt = d_cnt.download();
    for (int mi = 0; mi < m; ++mi) {
        const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r), k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);
        const auto scored = score_qsa_row(q_idx, ref_pool, mi, n_vis, 8);
        const int32_t* row = got_sel.data() + static_cast<std::size_t>(mi) * top_blocks;
        if (sort_output) {
            for (int i = 0; i < k_exp; ++i) SEPPIA_TEST_EQ(row[i], scored[i].second);
        } else {
            std::vector<int32_t> exp(k_exp);
            for (int i = 0; i < k_exp; ++i) exp[i] = scored[i].second;
            std::sort(exp.begin(), exp.end());
            for (int i = 0; i < k_exp; ++i) SEPPIA_TEST_EQ(row[i], exp[i]);
        }
    }
    std::printf("  qsa_fused_exact_%s blocks=%d m=%d top=%d sort=%d: PASS (bit-exact)\n",
                tag, n_blocks, m, top_blocks, sort_output ? 1 : 0);
}

void run_qsa_batch_append_parity(const GpuContext& gpu, int ratio, int layers, int prefix, int bucket,
                                 const std::vector<int>& rounds, bool graphed_dev, uint64_t seed) {
    Rng rng(seed);
    int total = prefix;
    for (int k : rounds) total += k;
    const int max_blocks = (total + bucket + ratio - 1) / ratio + 2;

    std::vector<DeviceArray<uint16_t>> d_k_ref, d_k_stash;
    std::vector<DeviceArray<float>> d_nw, d_tail_ref, d_tail_bat;
    std::vector<DeviceArray<uint8_t>> d_pool_ref, d_pool_bat;
    std::vector<std::vector<uint16_t>> h_k(layers);
    for (int l = 0; l < layers; ++l) {
        h_k[l] = to_bf16(randn_bf16(rng, static_cast<std::size_t>(total) * k_qsa_d, graphed_dev ? 1.0 : 0.7));
        d_k_ref.emplace_back(h_k[l]);
        d_k_stash.emplace_back(static_cast<std::size_t>(bucket) * k_qsa_d);
        d_nw.emplace_back(graphed_dev ? randn(rng, k_qsa_d, 0.5) : randn(rng, k_qsa_d, 0.25, 1.0));
        d_tail_ref.emplace_back(std::vector<float>(ratio * k_qsa_d, 0.0f));
        d_tail_bat.emplace_back(std::vector<float>(ratio * k_qsa_d, 0.0f));
        d_pool_ref.emplace_back(std::vector<uint8_t>(max_blocks * k_qsa_d, 0));
        d_pool_bat.emplace_back(std::vector<uint8_t>(max_blocks * k_qsa_d, 0));

        auto app = make_qsa_append(d_k_ref[l].get(), d_nw[l].get(), ratio, prefix, 0, nullptr,
                                   d_tail_ref[l].get(), d_pool_ref[l].get());
        attn::qsa_index_append(app, gpu.stream.get());
        app.k_raw_tail = d_tail_bat[l].get(); app.k_pool_fp8 = d_pool_bat[l].get();
        attn::qsa_index_append(app, gpu.stream.get());
    }

    DeviceArray<int64_t> d_pos(std::vector<int64_t>{0});
    DeviceArray<int32_t> d_keep(std::vector<int32_t>{0});
    attn::QsaIndexAppendBatch batch{};
    batch.layers = layers; batch.norm_eps = k_qsa_eps; batch.rotary_dim = k_qsa_rotary;
    batch.rope_theta = k_qsa_theta; batch.head_dim = k_qsa_d; batch.compress_ratio = ratio;
    for (int l = 0; l < layers; ++l) {
        batch.k_raw[l] = d_k_stash[l].get(); batch.k_norm_weight[l] = d_nw[l].get();
        batch.k_raw_tail[l] = d_tail_bat[l].get(); batch.k_pool_fp8[l] = d_pool_bat[l].get();
    }
    cuda::Graph graph;
    if (graphed_dev) {
        batch.tokens = bucket; batch.pos_dev = d_pos.get(); batch.tokens_dev = d_keep.get();
        graph.capture(gpu.stream.get(), [&] { attn::qsa_index_append_batch(batch, gpu.stream.get()); });
        graph.instantiate(gpu.stream.get());
    }

    int64_t cur = prefix;
    for (int keep : rounds) {
        for (int l = 0; l < layers; ++l) {
            std::vector<uint16_t> rows(static_cast<std::size_t>(bucket) * k_qsa_d, 0);
            std::copy_n(h_k[l].data() + static_cast<std::size_t>(cur) * k_qsa_d,
                        static_cast<std::size_t>(keep) * k_qsa_d, rows.data());
            if (keep < bucket) {
                const auto junk = to_bf16(randn_bf16(rng, static_cast<std::size_t>(bucket - keep) * k_qsa_d, 3.0));
                std::copy_n(junk.data(), junk.size(), rows.data() + static_cast<std::size_t>(keep) * k_qsa_d);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_k_stash[l].get(), rows.data(), rows.size() * 2,
                                       cudaMemcpyHostToDevice, gpu.stream.get()));
            for (int t = 0; t < keep; ++t) {
                attn::qsa_index_append(
                    make_qsa_append(d_k_ref[l].get() + static_cast<std::size_t>(cur + t) * k_qsa_d, d_nw[l].get(),
                                    ratio, 1, static_cast<int>(cur + t), nullptr, d_tail_ref[l].get(),
                                    d_pool_ref[l].get()),
                    gpu.stream.get());
            }
        }
        if (graphed_dev) {
            const int32_t k32 = keep;
            CUDA_CHECK(cudaMemcpyAsync(d_pos.get(), &cur, sizeof(cur), cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_keep.get(), &k32, sizeof(k32), cudaMemcpyHostToDevice, gpu.stream.get()));
            graph.launch(gpu.stream.get());
        } else {
            batch.tokens = keep; batch.pos0 = static_cast<int>(cur);
            attn::qsa_index_append_batch(batch, gpu.stream.get());
        }
        cur += keep;
    }
    gpu.sync();
    for (int l = 0; l < layers; ++l) {
        check_pool_and_tail_exact(d_pool_bat[l], d_pool_ref[l], d_tail_bat[l], d_tail_ref[l], cur, ratio);
    }
    std::printf("  qsa_batch_append(%s) r=%d layers=%d pos=%lld: bit-exact PASS\n",
                graphed_dev ? "graphed_dev" : "deferred", ratio, layers, static_cast<long long>(cur));
}

void test_qsa_speculative_append_save_tail_false(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_r = 4, k_budget = 256, k_tb = k_budget / k_r, k_wide = 16, k_acc = 5, k_next = 6;
    for (bool use_pos_dev : {false, true}) {
        for (int prefix : {303, 302}) {
            const int total_real = prefix + k_acc + k_next;
            const int max_blocks = (prefix + k_wide + k_next + k_r - 1) / k_r + 2;
            const auto k_real = to_bf16(randn_bf16(rng, total_real * k_qsa_d, 0.7));
            const auto k_junk = to_bf16(randn_bf16(rng, (k_wide - k_acc) * k_qsa_d, 2.5));
            std::vector<uint16_t> k_spec(k_wide * k_qsa_d);
            std::copy_n(k_real.data() + static_cast<std::size_t>(prefix) * k_qsa_d, k_acc * k_qsa_d, k_spec.data());
            std::copy_n(k_junk.data(), k_junk.size(), k_spec.data() + k_acc * k_qsa_d);

            DeviceArray<uint16_t> d_k_real(k_real), d_k_spec(k_spec),
                d_q_wide(to_bf16(randn_bf16(rng, k_wide * k_qsa_hq * k_qsa_d, 0.7)));
            DeviceArray<float> d_nw(randn(rng, k_qsa_d, 0.25, 1.0));
            auto d_tail_ref = DeviceArray<float>::zeroed(k_r * k_qsa_d);
            auto d_tail_def = DeviceArray<float>::zeroed(k_r * k_qsa_d);
            DeviceArray<uint8_t> d_pool_ref(max_blocks * k_qsa_d), d_pool_def(max_blocks * k_qsa_d);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{prefix});
            d_pool_ref.zero(gpu.stream.get()); d_pool_def.zero(gpu.stream.get());

            auto pre = make_qsa_append(d_k_real.get(), d_nw.get(), k_r, prefix, 0, nullptr, d_tail_ref.get(), d_pool_ref.get());
            attn::qsa_index_append(pre, gpu.stream.get());
            pre.k_raw_tail = d_tail_def.get(); pre.k_pool_fp8 = d_pool_def.get();
            attn::qsa_index_append(pre, gpu.stream.get());
            gpu.sync();
            const auto tail_before = d_tail_def.download();

            attn::qsa_index_append(make_qsa_append(d_k_spec.get(), d_nw.get(), k_r, k_wide, use_pos_dev ? 0 : prefix,
                                                   use_pos_dev ? d_pos.get() : nullptr, d_tail_def.get(), d_pool_def.get(), false),
                                   gpu.stream.get());
            for (int t = 0; t < k_acc; ++t) {
                attn::qsa_index_append(make_qsa_append(d_k_real.get() + static_cast<std::size_t>(prefix + t) * k_qsa_d,
                                                       d_nw.get(), k_r, 1, prefix + t, nullptr, d_tail_ref.get(), d_pool_ref.get()),
                                       gpu.stream.get());
            }
            const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_wide, max_blocks);
            DeviceArray<uint8_t> d_ws(ws_b);
            DeviceArray<int32_t> d_sel_spec(k_wide * k_tb), d_sel_ref(k_acc * k_tb);
            attn::qsa_index_select(make_qsa_select(d_q_wide.get(), d_pool_def.get(), k_wide, k_r, k_budget,
                                                   use_pos_dev ? 0 : prefix, use_pos_dev ? d_pos.get() : nullptr,
                                                   max_blocks, d_ws.get(), ws_b, d_sel_spec.get(), nullptr, true),
                                   gpu.stream.get());
            for (int t = 0; t < k_acc; ++t) {
                attn::qsa_index_select(
                    make_qsa_select(d_q_wide.get() + static_cast<std::size_t>(t) * k_qsa_hq * k_qsa_d, d_pool_ref.get(),
                                    1, k_r, k_budget, prefix + t, nullptr, max_blocks, d_ws.get(), ws_b,
                                    d_sel_ref.get() + static_cast<std::size_t>(t) * k_tb, nullptr, true),
                    gpu.stream.get());
            }
            gpu.sync();
            SEPPIA_TEST_CHECK(d_tail_def.download() == tail_before);
            const auto pm_r = d_pool_ref.download(), pm_d = d_pool_def.download();
            for (int i = 0; i < ((prefix + k_acc) / k_r) * k_qsa_d; ++i) SEPPIA_TEST_EQ(pm_d[i], pm_r[i]);
            const auto hs_s = d_sel_spec.download(), hs_r = d_sel_ref.download();
            for (int i = 0; i < k_acc * k_tb; ++i) SEPPIA_TEST_EQ(hs_s[i], hs_r[i]);

            attn::QsaIndexAppendBatch commit{};
            commit.layers = 1; commit.k_raw[0] = d_k_spec.get(); commit.k_norm_weight[0] = d_nw.get();
            commit.k_raw_tail[0] = d_tail_def.get(); commit.k_pool_fp8[0] = d_pool_def.get();
            commit.norm_eps = k_qsa_eps; commit.rotary_dim = k_qsa_rotary; commit.rope_theta = k_qsa_theta;
            commit.head_dim = k_qsa_d; commit.compress_ratio = k_r; commit.tokens = k_acc; commit.pos0 = prefix;
            attn::qsa_index_append_batch(commit, gpu.stream.get());

            auto nxt = make_qsa_append(d_k_real.get() + static_cast<std::size_t>(prefix + k_acc) * k_qsa_d,
                                       d_nw.get(), k_r, k_next, prefix + k_acc, nullptr, d_tail_ref.get(), d_pool_ref.get());
            attn::qsa_index_append(nxt, gpu.stream.get());
            nxt.k_raw_tail = d_tail_def.get(); nxt.k_pool_fp8 = d_pool_def.get();
            attn::qsa_index_append(nxt, gpu.stream.get());
            gpu.sync();
            check_pool_and_tail_exact(d_pool_def, d_pool_ref, d_tail_def, d_tail_ref, total_real, k_r);
        }
    }
    std::printf("  qsa_speculative_append_save_tail_false: bit-exact PASS\n");
}

void test_gqa_compact_and_restore_seal(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_p = kv::k_seal_sink_tokens, k_ring = kv::k_seal_ring_tokens, k_m = 8;
    auto read_slot = [](const std::vector<uint16_t>& sink, const std::vector<uint16_t>& win, int pos, int g, int d) {
        if (pos < k_p) return sink[(static_cast<std::size_t>(g) * k_p + pos) * k_d + d];
        return win[(static_cast<std::size_t>(g) * k_ring + ((pos - k_p) & (k_ring - 1))) * k_d + d];
    };
    for (int base_pos : {60, 124, 380}) {
        const int total = base_pos + k_m;
        DeviceArray<uint16_t> dk(to_bf16(randn_bf16(rng, total * k_hkv * k_d, 0.5))),
            dv(to_bf16(randn_bf16(rng, total * k_hkv * k_d, 0.5)));
        PackedKv kv_buf(fmt, total + 16);
        kv_buf.pack(gpu, fmt, dk.get(), dv.get(), total);
        gpu.sync();
        const auto pks = kv_buf.seal->k_sink.download(), pvs = kv_buf.seal->v_sink.download(),
                   pkw = kv_buf.seal->k_win.download(), pvw = kv_buf.seal->v_win.download();
        kernels::TreeCommit commit{};
        const std::array<int16_t, 4> slots = {0, 2, 5, 7};
        commit.count = 4;
        for (int j = 0; j < 4; ++j) commit.path[j] = slots[j];
        DeviceArray<kernels::TreeCommit> d_c(std::vector<kernels::TreeCommit>{commit});
        DeviceArray<int64_t> d_b(std::vector<int64_t>{base_pos});
        attn::GqaCompactKv ck{};
        ck.format = fmt; ck.pos_dev = d_b.get(); ck.layers = 1; ck.shape = k_shape;
        ck.k_sink[0] = kv_buf.seal->k_sink.get(); ck.v_sink[0] = kv_buf.seal->v_sink.get();
        ck.k_win[0] = kv_buf.seal->k_win.get();   ck.v_win[0] = kv_buf.seal->v_win.get();
        attn::gqa_compact_kv(ck, d_c.get(), gpu.stream.get());
        gpu.sync();
        const auto gks = kv_buf.seal->k_sink.download(), gvs = kv_buf.seal->v_sink.download(),
                   gkw = kv_buf.seal->k_win.download(), gvw = kv_buf.seal->v_win.download();
        for (int j = 0; j < 4; ++j)
            for (int g = 0; g < k_hkv; ++g)
                for (int d = 0; d < k_d; ++d) {
                    SEPPIA_TEST_EQ(read_slot(gks, gkw, base_pos + j, g, d), read_slot(pks, pkw, base_pos + slots[j], g, d));
                    SEPPIA_TEST_EQ(read_slot(gvs, gvw, base_pos + j, g, d), read_slot(pvs, pvw, base_pos + slots[j], g, d));
                }
    }

    const int pos0 = 420, n_wide = 24, keep = 7;
    DeviceArray<uint16_t> dk_p(to_bf16(randn_bf16(rng, pos0 * k_hkv * k_d, 0.5))),
        dv_p(to_bf16(randn_bf16(rng, pos0 * k_hkv * k_d, 0.5))),
        dk_s(to_bf16(randn_bf16(rng, n_wide * k_hkv * k_d, 1.5))),
        dv_s(to_bf16(randn_bf16(rng, n_wide * k_hkv * k_d, 1.5)));
    PackedKv kv_buf(fmt, pos0 + n_wide + 16);
    kv_buf.pack(gpu, fmt, dk_p.get(), dv_p.get(), pos0);
    gpu.sync();
    const auto kwb = kv_buf.seal->k_win.download(), vwb = kv_buf.seal->v_win.download();
    std::vector<uint16_t> bak;
    bak.reserve(kwb.size() + vwb.size());
    bak.insert(bak.end(), kwb.begin(), kwb.end());
    bak.insert(bak.end(), vwb.begin(), vwb.end());
    DeviceArray<uint16_t> d_bak(bak);

    kv_buf.pack(gpu, fmt, dk_s.get(), dv_s.get(), n_wide, pos0);
    gpu.sync();
    const auto kwm = kv_buf.seal->k_win.download(), vwm = kv_buf.seal->v_win.download();
    attn::GqaSealWinCopy rst{};
    rst.begin_pos = pos0 + keep; rst.end_pos = pos0 + n_wide; rst.layers = 1; rst.backup_base = d_bak.get();
    rst.k_win[0] = kv_buf.seal->k_win.get(); rst.v_win[0] = kv_buf.seal->v_win.get(); rst.shape = k_shape;
    attn::gqa_restore_seal_win(rst, gpu.stream.get());
    gpu.sync();
    const auto kwa = kv_buf.seal->k_win.download(), vwa = kv_buf.seal->v_win.download();
    for (int i = 0; i < n_wide; ++i) {
        const int rslot = (pos0 + i - k_p) & (k_ring - 1);
        for (int g = 0; g < k_hkv; ++g)
            for (int d = 0; d < k_d; ++d) {
                const std::size_t off = (static_cast<std::size_t>(g) * k_ring + rslot) * k_d + d;
                SEPPIA_TEST_EQ(kwa[off], i < keep ? kwm[off] : kwb[off]);
                SEPPIA_TEST_EQ(vwa[off], i < keep ? vwm[off] : vwb[off]);
            }
    }
    std::printf("  gqa_compact_and_restore_%s: bit-exact PASS\n", std::string(kv::name_of(fmt)).c_str());
}

void test_gqa_pack_and_index_append_seal(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const int pre_n = 300, step_n = 5, total = pre_n + step_n, max_blocks = (total + k_qsa_r - 1) / k_qsa_r;
    DeviceArray<uint16_t> dk(to_bf16(randn_bf16(rng, total * k_hkv * k_d, 0.5))),
        dv(to_bf16(randn_bf16(rng, total * k_hkv * k_d, 0.5))),
        dk_idx(to_bf16(randn_bf16(rng, total * k_qsa_d, 0.7)));
    DeviceArray<float> d_nw(randn(rng, k_qsa_d, 0.25, 1.0));
    auto d_tail_r = DeviceArray<float>::zeroed(k_qsa_r * k_qsa_d);
    auto d_tail_f = DeviceArray<float>::zeroed(k_qsa_r * k_qsa_d);
    auto d_pool_r = DeviceArray<uint8_t>::zeroed(max_blocks * k_qsa_d);
    auto d_pool_f = DeviceArray<uint8_t>::zeroed(max_blocks * k_qsa_d);
    PackedKv kv_r(kv::Format::seal2, total + 16), kv_f(kv::Format::seal2, total + 16);
    kv_r.pack(gpu, kv::Format::seal2, dk.get(), dv.get(), pre_n);
    kv_f.pack(gpu, kv::Format::seal2, dk.get(), dv.get(), pre_n);

    auto init = make_qsa_append(dk_idx.get(), d_nw.get(), k_qsa_r, pre_n, 0, nullptr, d_tail_r.get(), d_pool_r.get());
    attn::qsa_index_append(init, gpu.stream.get());
    init.k_raw_tail = d_tail_f.get(); init.k_pool_fp8 = d_pool_f.get();
    attn::qsa_index_append(init, gpu.stream.get());

    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pre_n});
    attn::GqaPackKv pk{};
    pk.format = kv::Format::seal2; pk.k = dk.get() + pre_n * k_hkv * k_d; pk.v = dv.get() + pre_n * k_hkv * k_d;
    pk.tokens = step_n; pk.pos_dev = d_pos.get(); pk.shape = k_shape;
    kv_r.bind(pk);
    attn::gqa_pack_kv(pk, gpu.stream.get());
    auto app = make_qsa_append(dk_idx.get() + pre_n * k_qsa_d, d_nw.get(), k_qsa_r, step_n, 0, d_pos.get(),
                               d_tail_r.get(), d_pool_r.get());
    attn::qsa_index_append(app, gpu.stream.get());

    attn::GqaPackKv pk_f = pk; kv_f.bind(pk_f);
    attn::QsaIndexAppend app_f = app; app_f.k_raw_tail = d_tail_f.get(); app_f.k_pool_fp8 = d_pool_f.get();
    attn::gqa_pack_and_index_append(pk_f, app_f, gpu.stream.get());
    gpu.sync();
    SEPPIA_TEST_CHECK(kv_f.seal->k_sink.download() == kv_r.seal->k_sink.download() &&
                      kv_f.seal->v_sink.download() == kv_r.seal->v_sink.download() &&
                      kv_f.seal->k_win.download() == kv_r.seal->k_win.download() &&
                      kv_f.seal->v_win.download() == kv_r.seal->v_win.download() &&
                      d_pool_f.download() == d_pool_r.download() && d_tail_f.download() == d_tail_r.download());
    std::printf("  gqa_pack_and_index_append_seal2: bit-exact PASS\n");
}

void test_gqa_decode_188sm_and_pdl(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const int total_ctx = 2048;
    DeviceArray<uint16_t> dk(to_bf16(randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5))),
        dv(to_bf16(randn_bf16(rng, total_ctx * k_hkv * k_d, 0.5)));
    PackedKv kv_buf(kv::Format::seal2, total_ctx);
    kv_buf.pack(gpu, kv::Format::seal2, dk.get(), dv.get(), total_ctx);
    for (int m : {1, 8}) {
        DeviceArray<uint16_t> dq(to_bf16(randn_bf16(rng, m * k_hq * k_d, 0.5))),
            out_r(m * k_hq * k_d), out_188(m * k_hq * k_d);
        const std::size_t sb = attn::gqa_decode_scratch_bytes(m, k_shape);
        DeviceArray<uint8_t> d_sc(sb);
        attn::GqaDecode dec{};
        dec.q = dq.get(); dec.m = m; dec.format = kv::Format::seal2; kv_buf.bind(dec);
        dec.pos0 = total_ctx - m; dec.max_ctx_tokens = total_ctx; dec.scratch = d_sc.get();
        dec.scratch_bytes = sb; dec.out = out_r.get(); dec.shape = k_shape; dec.sms = 0;
        attn::gqa_decode(dec, gpu.stream.get());
        dec.out = out_188.get(); dec.sms = 188;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();
        const auto gr = bf16_download(out_r), g188 = bf16_download(out_188);
        const std::vector<double> rd(gr.begin(), gr.end());
        const double rel = rel_l2(g188, rd), cos = cosine(g188, rd);
        SEPPIA_TEST_CHECK(rel < 1e-2 && cos > 0.9999);
        std::printf("  gqa_decode_188sm_pdl_seal2 ctx=%d m=%d: rel=%.6f cos=%.6f PASS\n", total_ctx, m, rel, cos);
    }
}

void test_gqa_seal_win_copy_backup_restore(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_p = kv::k_seal_sink_tokens, k_ring = kv::k_seal_ring_tokens, k_layers = 3;
    const std::size_t ve = static_cast<std::size_t>(k_hkv) * k_ring * k_d;
    std::vector<DeviceArray<uint16_t>> d_kw, d_vw;
    std::vector<std::vector<uint16_t>> init_kw(k_layers), init_vw(k_layers);
    for (int l = 0; l < k_layers; ++l) {
        init_kw[l] = to_bf16(randn_bf16(rng, ve, 1.0));
        init_vw[l] = to_bf16(randn_bf16(rng, ve, 1.0));
        d_kw.emplace_back(init_kw[l]); d_vw.emplace_back(init_vw[l]);
    }
    DeviceArray<uint16_t> d_bak(k_layers * 2 * ve);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{0});
    DeviceArray<int32_t> d_keep(std::vector<int32_t>{0}), d_total(std::vector<int32_t>{0});

    attn::GqaSealWinCopy dev_bak{};
    dev_bak.pos_dev = d_pos.get(); dev_bak.tokens_dev = d_total.get(); dev_bak.layers = k_layers;
    dev_bak.backup_base = d_bak.get(); dev_bak.shape = k_shape;
    attn::GqaSealWinCopy dev_rst = dev_bak;
    dev_rst.offset_dev = d_keep.get();
    for (int l = 0; l < k_layers; ++l) {
        dev_bak.k_win[l] = dev_rst.k_win[l] = d_kw[l].get();
        dev_bak.v_win[l] = dev_rst.v_win[l] = d_vw[l].get();
    }
    cuda::Graph bak_g, rst_g;
    bak_g.capture(gpu.stream.get(), [&] { attn::gqa_backup_seal_win(dev_bak, gpu.stream.get()); });
    bak_g.instantiate(gpu.stream.get());
    rst_g.capture(gpu.stream.get(), [&] { attn::gqa_restore_seal_win(dev_rst, gpu.stream.get()); });
    rst_g.instantiate(gpu.stream.get());

    struct Case { int64_t pos0; int32_t total, keep; bool dev; };
    for (const Case& tc : {Case{64, 16, 4, false}, {64, 16, 16, true}, {120, 16, 4, false},
                           {120, 16, 10, true}, {120, 16, 16, true}, {376, 32, 11, false},
                           {376, 32, 11, true}, {376, 32, 32, true}, {420, 64, 1, true}, {420, 64, 64, true}}) {
        for (int l = 0; l < k_layers; ++l) {
            CUDA_CHECK(cudaMemcpyAsync(d_kw[l].get(), init_kw[l].data(), ve * 2, cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vw[l].get(), init_vw[l].data(), ve * 2, cudaMemcpyHostToDevice, gpu.stream.get()));
        }
        d_bak.poison(0x5A, gpu.stream.get());
        if (tc.dev) {
            CUDA_CHECK(cudaMemcpyAsync(d_pos.get(), &tc.pos0, 8, cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_keep.get(), &tc.keep, 4, cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_total.get(), &tc.total, 4, cudaMemcpyHostToDevice, gpu.stream.get()));
            bak_g.launch(gpu.stream.get());
        } else {
            auto hb = dev_bak; hb.pos_dev = nullptr; hb.tokens_dev = nullptr;
            hb.begin_pos = tc.pos0; hb.end_pos = tc.pos0 + tc.total;
            attn::gqa_backup_seal_win(hb, gpu.stream.get());
        }
        gpu.sync();
        auto spec_kw = init_kw, spec_vw = init_vw;
        for (int l = 0; l < k_layers; ++l) {
            for (int64_t pos = std::max<int64_t>(tc.pos0, k_p); pos < tc.pos0 + tc.total; ++pos) {
                const int rs = static_cast<int>((pos - k_p) & (k_ring - 1));
                for (int g = 0; g < k_hkv; ++g)
                    for (int d = 0; d < k_d; ++d) {
                        const std::size_t off = (static_cast<std::size_t>(g) * k_ring + rs) * k_d + d;
                        spec_kw[l][off] ^= 0x3C00u; spec_vw[l][off] ^= 0x5555u;
                    }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_kw[l].get(), spec_kw[l].data(), ve * 2, cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vw[l].get(), spec_vw[l].data(), ve * 2, cudaMemcpyHostToDevice, gpu.stream.get()));
        }
        if (tc.dev) {
            rst_g.launch(gpu.stream.get());
        } else {
            auto hr = dev_rst; hr.pos_dev = nullptr; hr.offset_dev = nullptr; hr.tokens_dev = nullptr;
            hr.begin_pos = tc.pos0 + tc.keep; hr.end_pos = tc.pos0 + tc.total;
            attn::gqa_restore_seal_win(hr, gpu.stream.get());
        }
        gpu.sync();
        for (int l = 0; l < k_layers; ++l) {
            auto exp_k = spec_kw[l], exp_v = spec_vw[l];
            for (int64_t pos = std::max<int64_t>(tc.pos0 + tc.keep, k_p); pos < tc.pos0 + tc.total; ++pos) {
                const int rs = static_cast<int>((pos - k_p) & (k_ring - 1));
                for (int g = 0; g < k_hkv; ++g)
                    for (int d = 0; d < k_d; ++d) {
                        const std::size_t off = (static_cast<std::size_t>(g) * k_ring + rs) * k_d + d;
                        exp_k[off] = init_kw[l][off]; exp_v[off] = init_vw[l][off];
                    }
            }
            SEPPIA_TEST_CHECK(d_kw[l].download() == exp_k && d_vw[l].download() == exp_v);
        }
    }
    std::printf("  gqa_seal_win_copy_backup_restore (scalar + graphed dev-args): bit-exact PASS\n");
}

void test_gqa_outlier_dynamic_range(const GpuContext& gpu) {
    constexpr int k_ctx = 96;
    constexpr int k_m = 4;
    constexpr int k_pos0 = k_ctx - k_m;
    Rng rng(501);
    auto q = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_hq * k_d, 0.25);
    auto k = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    auto v = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    for (int t = 0; t < k_ctx; ++t) {
        for (int h = 0; h < k_hkv; ++h) {
            const std::size_t base = (static_cast<std::size_t>(t) * k_hkv + h) * k_d;
            const float sign = ((t + h) & 1) ? -1.0f : 1.0f;
            k[base + 3] = sign * 900.0f;
            v[base + 7] = sign * 1100.0f;
            v[base + 135] = -sign * 850.0f;
        }
    }
    const auto decode_bf16 = [](const std::vector<uint16_t>& src) {
        std::vector<float> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return out;
    };
    const auto q_bf = to_bf16(q);
    const auto k_bf = to_bf16(k);
    const auto v_bf = to_bf16(v);
    const auto q_f = decode_bf16(q_bf);
    const auto k_f = decode_bf16(k_bf);
    const auto v_f = decode_bf16(v_bf);
    const auto ref = cpu_gqa_ref(q_f, k_f, v_f, nullptr, 0, 0, k_m, k_pos0);

    const std::size_t sb = attn::gqa_decode_scratch_bytes(k_m, k_shape);
    DeviceArray<uint16_t> d_q(q_bf), d_k(k_bf), d_v(v_bf), d_out(q_bf.size());
    DeviceArray<uint8_t> d_sc(sb);

    const auto run_fmt = [&](kv::Format fmt) -> std::tuple<double, double, double> {
        PackedKv kv_buf(fmt, k_ctx + 32);
        kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), k_ctx);
        attn::GqaDecode dec{};
        dec.q = d_q.get();
        dec.out = d_out.get();
        dec.m = k_m;
        dec.pos0 = k_pos0;
        dec.format = fmt;
        dec.shape = k_shape;
        dec.scratch = d_sc.get();
        dec.scratch_bytes = sb;
        kv_buf.bind(dec);
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();
        const auto got = decode_bf16(d_out.download());
        double dot = 0.0;
        double n_ref = 0.0;
        double n_got = 0.0;
        double n_err = 0.0;
        double max_abs = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(got[i]));
            const double diff = ref[i] - static_cast<double>(got[i]);
            dot += ref[i] * static_cast<double>(got[i]);
            n_ref += ref[i] * ref[i];
            n_got += static_cast<double>(got[i]) * static_cast<double>(got[i]);
            n_err += diff * diff;
            max_abs = std::max(max_abs, std::abs(diff));
        }
        return std::tuple{dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12),
                          std::sqrt(n_err / (n_ref + 1e-18)), max_abs};
    };

    const auto [cos_bf16, rel_bf16, err_bf16] = run_fmt(kv::Format::bf16);
    SEPPIA_TEST_CHECK(cos_bf16 >= 0.9999 && err_bf16 <= 16.0);

    const auto [cos_fp8, rel_fp8, err_fp8] = run_fmt(kv::Format::fp8);
    std::printf("  gqa_outlier_dynamic_range (+-1100): bf16(cos=%.6f rel=%.5f err=%.2f) fp8(cos=%.6f rel=%.5f err=%.2f scaled) seal*: finite PASS\n",
                cos_bf16, rel_bf16, err_bf16, cos_fp8, rel_fp8, err_fp8);
    SEPPIA_TEST_CHECK(std::isfinite(cos_fp8) && cos_fp8 > 0.999 && rel_fp8 < 0.03 && err_fp8 < 60.0);

    const std::array<std::tuple<kv::Format, const char*, double, double>, 4> seal_specs{{
        {kv::Format::seal4, "seal4", 0.995, 0.12},
        {kv::Format::seal42, "seal42", 0.990, 0.16},
        {kv::Format::seal3, "seal3", 0.980, 0.22},
        {kv::Format::seal2, "seal2", 0.920, 0.42},
    }};
    for (const auto& [seal_fmt, name, min_cos, max_rel] : seal_specs) {
        const auto [cos_s, rel_s, err_s] = run_fmt(seal_fmt);
        std::printf("  gqa_outlier_dynamic_range %s: cos=%.6f rel=%.5f err=%.2f\n", name, cos_s,
                    rel_s, err_s);
        SEPPIA_TEST_CHECK(std::isfinite(cos_s) && std::isfinite(rel_s) && std::isfinite(err_s));
        SEPPIA_TEST_CHECK(cos_s >= min_cos && rel_s <= max_rel);
    }
}

void test_gqa_int8_outliers_vs_fp8(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_ctx = 517;
    constexpr int k_m_dec = 8;
    constexpr int k_pre_tail = 64;
    constexpr int k_budget = 256;
    constexpr int k_tb = k_budget / k_qsa_r;

    auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    const auto q_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hq * k_d, 0.25);

    for (int t = 0; t < k_ctx; t += 7) {
        for (int g = 0; g < k_hkv; ++g) {
            const std::size_t base = (static_cast<std::size_t>(t) * k_hkv + g) * k_d;
            const float sign = ((t + g) & 1) ? -1.0f : 1.0f;
            k_all[base + ((t * 13) % k_d)] = sign * 1000.0f;
            v_all[base + ((t * 29 + 5) % k_d)] = -sign * 1000.0f;
        }
    }
    const auto k_bf16 = to_bf16(k_all);
    const auto v_bf16 = to_bf16(v_all);
    const auto q_bf16 = to_bf16(q_all);
    DeviceArray<uint16_t> d_k(k_bf16), d_v(v_bf16), d_q(q_bf16);

    const auto run_format = [&](kv::Format fmt, int m_dec) {
        PackedKv kv_buf(fmt, k_ctx);
        kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), k_ctx);

        DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(k_pre_tail) * k_hq * k_d);
        DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_dec) * k_hq * k_d);
        const int pre_pos0 = k_ctx - k_pre_tail;
        attn::GqaPrefill pre{};
        pre.q = d_q.get() + static_cast<std::size_t>(pre_pos0) * k_hq * k_d;
        pre.format = fmt;
        kv_buf.bind(pre);
        pre.tokens = k_pre_tail;
        pre.pos0 = pre_pos0;
        pre.kv_len = k_ctx;
        pre.out = d_out_pre.get();
        pre.shape = k_shape;
        attn::gqa_prefill(pre, gpu.stream.get());

        const int dec_pos0 = k_ctx - m_dec;
        const std::size_t sb = attn::gqa_decode_scratch_bytes(m_dec, k_shape);
        DeviceArray<uint8_t> d_sc(sb);
        attn::GqaDecode dec{};
        dec.q = d_q.get() + static_cast<std::size_t>(dec_pos0) * k_hq * k_d;
        dec.m = m_dec;
        dec.format = fmt;
        kv_buf.bind(dec);
        dec.pos0 = dec_pos0;
        dec.max_ctx_tokens = k_ctx;
        dec.scratch = d_sc.get();
        dec.scratch_bytes = sb;
        dec.out = d_out_dec.get();
        dec.shape = k_shape;
        attn::gqa_decode(dec, gpu.stream.get());

        std::vector<int32_t> sel(static_cast<std::size_t>(k_pre_tail) * k_tb);
        const int n_vis = pre_pos0 / k_qsa_r;
        for (int ti = 0; ti < k_pre_tail; ++ti) {
            for (int bi = 0; bi < k_tb; ++bi) {
                sel[static_cast<std::size_t>(ti) * k_tb + bi] = (bi * 2 + (ti & 1)) % n_vis;
            }
        }
        DeviceArray<int32_t> d_sel(sel);
        DeviceArray<uint16_t> d_out_sp(static_cast<std::size_t>(k_pre_tail) * k_hq * k_d);
        attn::GqaPrefill sp = pre;
        sp.selected_blocks = d_sel.get();
        sp.top_blocks = k_tb;
        sp.compress_ratio = k_qsa_r;
        sp.budget_tokens = k_budget;
        sp.out = d_out_sp.get();
        attn::gqa_prefill(sp, gpu.stream.get());
        gpu.sync();
        return std::tuple{bf16_download(d_out_pre), bf16_download(d_out_dec),
                          bf16_download(d_out_sp)};
    };

    for (int m_dec : {1, k_m_dec}) {
        const auto [ref_pre_f, ref_dec_f, ref_sp_f] = run_format(kv::Format::bf16, m_dec);
        const auto [i8_pre, i8_dec, i8_sp] = run_format(kv::Format::int8, m_dec);
        const auto [fp8_pre, fp8_dec, fp8_sp] = run_format(kv::Format::fp8, m_dec);

        const std::vector<double> ref_pre(ref_pre_f.begin(), ref_pre_f.end());
        const std::vector<double> ref_dec(ref_dec_f.begin(), ref_dec_f.end());
        const std::vector<double> ref_sp(ref_sp_f.begin(), ref_sp_f.end());

        const double i8_pre_cos = cosine(i8_pre, ref_pre);
        const double i8_dec_cos = cosine(i8_dec, ref_dec);
        const double i8_sp_cos = cosine(i8_sp, ref_sp);
        const double i8_dec_rel = rel_l2(i8_dec, ref_dec);
        const double fp8_pre_cos = cosine(fp8_pre, ref_pre);
        const double fp8_dec_cos = cosine(fp8_dec, ref_dec);
        const double fp8_sp_cos = cosine(fp8_sp, ref_sp);
        const double fp8_dec_rel = rel_l2(fp8_dec, ref_dec);
        const double fp8_pre_rel = rel_l2(fp8_pre, ref_pre);
        const double fp8_sp_rel = rel_l2(fp8_sp, ref_sp);

        std::printf("  gqa_int8_outliers_vs_fp8 m=%d: i8(pre=%.6f dec=%.6f sp=%.6f rel=%.5f) fp8(pre=%.6f dec=%.6f sp=%.6f pre_rel=%.5f dec_rel=%.5f sp_rel=%.5f)\n",
                    m_dec, i8_pre_cos, i8_dec_cos, i8_sp_cos, i8_dec_rel, fp8_pre_cos, fp8_dec_cos,
                    fp8_sp_cos, fp8_pre_rel, fp8_dec_rel, fp8_sp_rel);
        SEPPIA_TEST_CHECK(i8_pre_cos > 0.9999);
        SEPPIA_TEST_CHECK(i8_dec_cos > 0.9999);
        SEPPIA_TEST_CHECK(i8_sp_cos > 0.9995);
        SEPPIA_TEST_CHECK(i8_dec_rel < 0.015);
        SEPPIA_TEST_CHECK(fp8_pre_cos > 0.9999 && fp8_pre_rel < 0.01);
        SEPPIA_TEST_CHECK(fp8_dec_cos > 0.9999 && fp8_dec_rel < 0.01);
        SEPPIA_TEST_CHECK(fp8_sp_cos > 0.985 && fp8_sp_rel < 0.18);
    }

    auto v_out_only = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    auto k_normed = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
    for (int t = 0; t < k_ctx; t += 7) {
        for (int g = 0; g < k_hkv; ++g) {
            const std::size_t base = (static_cast<std::size_t>(t) * k_hkv + g) * k_d;
            v_out_only[base + ((t * 29 + 5) % k_d)] = (((t + g) & 1) ? 1.0f : -1.0f) * 1100.0f;
        }
    }
    DeviceArray<uint16_t> d_kn(to_bf16(k_normed)), d_vo(to_bf16(v_out_only));
    const int pre_pos0 = k_ctx - k_pre_tail;
    const int n_vis = pre_pos0 / k_qsa_r;
    std::vector<int32_t> sel_vo(static_cast<std::size_t>(k_pre_tail) * k_tb);
    for (int ti = 0; ti < k_pre_tail; ++ti) {
        for (int bi = 0; bi < k_tb; ++bi) {
            sel_vo[static_cast<std::size_t>(ti) * k_tb + bi] = (bi * 2 + (ti & 1)) % n_vis;
        }
    }
    DeviceArray<int32_t> d_sel_vo(sel_vo);
    auto run_sp_vo = [&](kv::Format fmt) {
        PackedKv kv_buf(fmt, k_ctx);
        kv_buf.pack(gpu, fmt, d_kn.get(), d_vo.get(), k_ctx);
        DeviceArray<uint16_t> d_o(static_cast<std::size_t>(k_pre_tail) * k_hq * k_d);
        attn::GqaPrefill sp{};
        sp.q = d_q.get() + static_cast<std::size_t>(pre_pos0) * k_hq * k_d;
        sp.format = fmt;
        kv_buf.bind(sp);
        sp.tokens = k_pre_tail;
        sp.pos0 = pre_pos0;
        sp.kv_len = k_ctx;
        sp.selected_blocks = d_sel_vo.get();
        sp.top_blocks = k_tb;
        sp.compress_ratio = k_qsa_r;
        sp.budget_tokens = k_budget;
        sp.out = d_o.get();
        sp.shape = k_shape;
        attn::gqa_prefill(sp, gpu.stream.get());
        gpu.sync();
        return bf16_download(d_o);
    };
    const auto sp_vo_ref_f = run_sp_vo(kv::Format::bf16);
    const std::vector<double> sp_vo_ref(sp_vo_ref_f.begin(), sp_vo_ref_f.end());
    const auto sp_vo_fp8 = run_sp_vo(kv::Format::fp8);
    const double vo_cos = cosine(sp_vo_fp8, sp_vo_ref);
    const double vo_rel = rel_l2(sp_vo_fp8, sp_vo_ref);
    std::printf("  gqa_fp8tc_sparse_v_outliers (+-1100): cos=%.6f rel=%.5f\n", vo_cos, vo_rel);
    SEPPIA_TEST_CHECK(vo_cos > 0.999 && vo_rel < 0.03);
}

void test_gqa_int8_compact_append_and_fail_closed(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_base = 64;
    constexpr int k_m = 8;
    constexpr int k_total = k_base + k_m;
    const auto k_h = randn_bf16(rng, static_cast<std::size_t>(k_total) * k_hkv * k_d, 12.0);
    const auto v_h = randn_bf16(rng, static_cast<std::size_t>(k_total) * k_hkv * k_d, 12.0);
    DeviceArray<uint16_t> d_k(to_bf16(k_h)), d_v(to_bf16(v_h));

    kernels::TreeCommit commit{};
    const std::array<int16_t, 4> slots = {0, 2, 5, 7};
    commit.count = 4;
    for (int j = 0; j < 4; ++j) commit.path[j] = slots[static_cast<std::size_t>(j)];
    DeviceArray<kernels::TreeCommit> d_c(std::vector<kernels::TreeCommit>{commit});
    DeviceArray<int64_t> d_b(std::vector<int64_t>{k_base});

    for (kv::Format aux_fmt : {kv::Format::int8, kv::Format::fp8}) {
        PackedKv kv_buf(aux_fmt, k_total + 16);
        kv_buf.pack(gpu, aux_fmt, d_k.get(), d_v.get(), k_total);
        gpu.sync();
        const auto pre_k = kv_buf.k_fp8.download();
        const auto pre_v = kv_buf.v_fp8.download();
        const auto pre_aux = kv_buf.aux_i8.download();

        attn::GqaCompactKv ck{};
        ck.format = aux_fmt;
        ck.pos_dev = d_b.get();
        ck.layers = 1;
        ck.shape = k_shape;
        ck.k_cache[0] = kv_buf.k_cache;
        ck.v_cache[0] = kv_buf.v_cache;
        ck.aux_cache[0] = kv_buf.aux_cache;
        attn::gqa_compact_kv(ck, d_c.get(), gpu.stream.get());
        gpu.sync();

        const auto got_k = kv_buf.k_fp8.download();
        const auto got_v = kv_buf.v_fp8.download();
        const auto got_aux = kv_buf.aux_i8.download();
        const std::size_t kv_tok_bytes = static_cast<std::size_t>(k_hkv) * k_d;
        const std::size_t aux_tok_bytes =
            static_cast<std::size_t>(k_hkv) *
            (aux_fmt == kv::Format::fp8 ? attn::gqa_fp8_aux_token_bytes()
                                        : attn::gqa_i8_aux_token_bytes(k_d));
        for (int j = 0; j < 4; ++j) {
            const std::size_t dst_tok = static_cast<std::size_t>(k_base + j);
            const std::size_t src_tok =
                static_cast<std::size_t>(k_base + slots[static_cast<std::size_t>(j)]);
            for (std::size_t b = 0; b < kv_tok_bytes; ++b) {
                SEPPIA_TEST_EQ(got_k[dst_tok * kv_tok_bytes + b], pre_k[src_tok * kv_tok_bytes + b]);
                SEPPIA_TEST_EQ(got_v[dst_tok * kv_tok_bytes + b], pre_v[src_tok * kv_tok_bytes + b]);
            }
            for (std::size_t b = 0; b < aux_tok_bytes; ++b) {
                SEPPIA_TEST_EQ(got_aux[dst_tok * aux_tok_bytes + b],
                               pre_aux[src_tok * aux_tok_bytes + b]);
            }
        }

        const int pre_n = 300, step_n = 5, tot_a = pre_n + step_n;
        const int max_blocks = (tot_a + k_qsa_r - 1) / k_qsa_r;
        DeviceArray<uint16_t> dk_a(to_bf16(randn_bf16(rng, tot_a * k_hkv * k_d, 10.0))),
            dv_a(to_bf16(randn_bf16(rng, tot_a * k_hkv * k_d, 10.0))),
            dk_idx(to_bf16(randn_bf16(rng, tot_a * k_qsa_d, 0.7)));
        DeviceArray<float> d_nw(randn(rng, k_qsa_d, 0.25, 1.0));
        auto d_tail_r = DeviceArray<float>::zeroed(k_qsa_r * k_qsa_d);
        auto d_tail_f = DeviceArray<float>::zeroed(k_qsa_r * k_qsa_d);
        auto d_pool_r = DeviceArray<uint8_t>::zeroed(max_blocks * k_qsa_d);
        auto d_pool_f = DeviceArray<uint8_t>::zeroed(max_blocks * k_qsa_d);
        PackedKv kv_r(aux_fmt, tot_a + 16), kv_f(aux_fmt, tot_a + 16);
        kv_r.pack(gpu, aux_fmt, dk_a.get(), dv_a.get(), pre_n);
        kv_f.pack(gpu, aux_fmt, dk_a.get(), dv_a.get(), pre_n);
        auto init = make_qsa_append(dk_idx.get(), d_nw.get(), k_qsa_r, pre_n, 0, nullptr,
                                    d_tail_r.get(), d_pool_r.get());
        attn::qsa_index_append(init, gpu.stream.get());
        init.k_raw_tail = d_tail_f.get();
        init.k_pool_fp8 = d_pool_f.get();
        attn::qsa_index_append(init, gpu.stream.get());

        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pre_n});
        attn::GqaPackKv pk{};
        pk.format = aux_fmt;
        pk.k = dk_a.get() + pre_n * k_hkv * k_d;
        pk.v = dv_a.get() + pre_n * k_hkv * k_d;
        pk.tokens = step_n;
        pk.pos_dev = d_pos.get();
        pk.shape = k_shape;
        kv_r.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
        auto app = make_qsa_append(dk_idx.get() + pre_n * k_qsa_d, d_nw.get(), k_qsa_r, step_n, 0,
                                   d_pos.get(), d_tail_r.get(), d_pool_r.get());
        attn::qsa_index_append(app, gpu.stream.get());

        attn::GqaPackKv pk_f = pk;
        kv_f.bind(pk_f);
        attn::QsaIndexAppend app_f = app;
        app_f.k_raw_tail = d_tail_f.get();
        app_f.k_pool_fp8 = d_pool_f.get();
        attn::gqa_pack_and_index_append(pk_f, app_f, gpu.stream.get());
        gpu.sync();
        SEPPIA_TEST_CHECK(kv_f.k_fp8.download() == kv_r.k_fp8.download() &&
                          kv_f.v_fp8.download() == kv_r.v_fp8.download() &&
                          kv_f.aux_i8.download() == kv_r.aux_i8.download() &&
                          d_pool_f.download() == d_pool_r.download() &&
                          d_tail_f.download() == d_tail_r.download());
    }

    PackedKv kv_buf(kv::Format::int8, k_total + 16);
    DeviceArray<uint16_t> d_q1(k_hq * k_d), d_o1(k_hq * k_d);
    const std::size_t sb = attn::gqa_decode_scratch_bytes(1, k_shape);
    DeviceArray<uint8_t> d_sc(sb);
    const std::array<kv::Format, 5> unsupported = {
        kv::Format::k8v4, kv::Format::int4, kv::Format::fp4, kv::Format::tq4, kv::Format::tq3};
    for (kv::Format bad : unsupported) {
        auto expect_throw = [&](auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::exception&) {
                threw = true;
            }
            SEPPIA_TEST_CHECK(threw);
        };
        expect_throw([&] {
            attn::GqaPackKv p{};
            p.format = bad;
            p.k = d_k.get();
            p.v = d_v.get();
            p.tokens = 1;
            p.k_cache = kv_buf.k_cache;
            p.v_cache = kv_buf.v_cache;
            p.aux_cache = kv_buf.aux_cache;
            p.shape = k_shape;
            attn::gqa_pack_kv(p, gpu.stream.get());
        });
        expect_throw([&] {
            attn::GqaDecode d{};
            d.q = d_q1.get();
            d.m = 1;
            d.format = bad;
            d.k_cache = kv_buf.k_cache;
            d.v_cache = kv_buf.v_cache;
            d.aux_cache = kv_buf.aux_cache;
            d.pos0 = 0;
            d.max_ctx_tokens = 16;
            d.scratch = d_sc.get();
            d.scratch_bytes = sb;
            d.out = d_o1.get();
            d.shape = k_shape;
            attn::gqa_decode(d, gpu.stream.get());
        });
        expect_throw([&] {
            attn::GqaPrefill pr{};
            pr.q = d_q1.get();
            pr.format = bad;
            pr.k_cache = kv_buf.k_cache;
            pr.v_cache = kv_buf.v_cache;
            pr.aux_cache = kv_buf.aux_cache;
            pr.tokens = 1;
            pr.pos0 = 0;
            pr.kv_len = 1;
            pr.out = d_o1.get();
            pr.shape = k_shape;
            attn::gqa_prefill(pr, gpu.stream.get());
        });
        expect_throw([&] {
            attn::GqaCompactKv cm{};
            cm.format = bad;
            cm.pos_dev = d_b.get();
            cm.layers = 1;
            cm.k_cache[0] = kv_buf.k_cache;
            cm.v_cache[0] = kv_buf.v_cache;
            cm.aux_cache[0] = kv_buf.aux_cache;
            cm.shape = k_shape;
            attn::gqa_compact_kv(cm, d_c.get(), gpu.stream.get());
        });
    }
    auto expect_throw_null_aux = [&](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    };
    expect_throw_null_aux([&] {
        attn::GqaPackKv p{};
        p.format = kv::Format::fp8;
        p.k = d_k.get();
        p.v = d_v.get();
        p.tokens = 1;
        p.k_cache = kv_buf.k_cache;
        p.v_cache = kv_buf.v_cache;
        p.shape = k_shape;
        attn::gqa_pack_kv(p, gpu.stream.get());
    });
    expect_throw_null_aux([&] {
        attn::GqaDecode d{};
        d.q = d_q1.get();
        d.m = 1;
        d.format = kv::Format::fp8;
        d.k_cache = kv_buf.k_cache;
        d.v_cache = kv_buf.v_cache;
        d.pos0 = 0;
        d.max_ctx_tokens = 16;
        d.scratch = d_sc.get();
        d.scratch_bytes = sb;
        d.out = d_o1.get();
        d.shape = k_shape;
        attn::gqa_decode(d, gpu.stream.get());
    });
    expect_throw_null_aux([&] {
        attn::GqaPrefill pr{};
        pr.q = d_q1.get();
        pr.format = kv::Format::fp8;
        pr.k_cache = kv_buf.k_cache;
        pr.v_cache = kv_buf.v_cache;
        pr.tokens = 1;
        pr.pos0 = 0;
        pr.kv_len = 1;
        pr.out = d_o1.get();
        pr.shape = k_shape;
        attn::gqa_prefill(pr, gpu.stream.get());
    });
    expect_throw_null_aux([&] {
        attn::GqaCompactKv cm{};
        cm.format = kv::Format::fp8;
        cm.pos_dev = d_b.get();
        cm.layers = 1;
        cm.k_cache[0] = kv_buf.k_cache;
        cm.v_cache[0] = kv_buf.v_cache;
        cm.shape = k_shape;
        attn::gqa_compact_kv(cm, d_c.get(), gpu.stream.get());
    });
    std::printf("  gqa_int8_compact_append_and_fail_closed: bit-exact & fail-closed PASS\n");
}

void test_gqa_prefill_sparse_i8tc_vs_fp64_oracle(const GpuContext& gpu, bool fast) {
    Rng rng(202612181ULL);

    struct I8Case {
        int kv_len;
        int tokens;
        int top_blocks;
        bool paged;
        bool gate;
        bool outliers;
        bool subnormal;
    };
    const std::vector<I8Case> cases =
        fast ? std::vector<I8Case>{
                   {128, 7, 16, false, true, false, false},
                   {129, 9, 16, true, false, true, false},
                   {500, 8, 64, false, true, false, true},
                   {513, 32, 64, true, true, true, false},
                   {2048, 1, 64, false, false, false, false},
                   {8192, 9, 512, true, true, false, false},
               }
             : std::vector<I8Case>{
                   {128, 1, 16, false, false, false, false},
                   {129, 7, 16, true, true, true, false},
                   {500, 8, 64, false, true, false, true},
                   {512, 9, 64, true, false, true, false},
                   {513, 32, 64, false, true, true, false},
                   {2048, 65, 64, true, true, false, false},
                   {8192, 9, 512, false, true, true, false},
                   {16384, 8, 512, true, false, false, false},
               };

    for (const I8Case& tc : cases) {
        const int pos0 = tc.kv_len - tc.tokens;
        auto q_h = randn_bf16(rng, static_cast<std::size_t>(tc.tokens) * k_hq * k_d, 0.5);
        auto k_h = randn_bf16(rng, static_cast<std::size_t>(tc.kv_len) * k_hkv * k_d, 0.5);
        auto v_h = randn_bf16(rng, static_cast<std::size_t>(tc.kv_len) * k_hkv * k_d, 0.5);
        if (tc.outliers) {
            for (int t = 0; t < tc.kv_len; t += 5) {
                for (int g = 0; g < k_hkv; ++g) {
                    const std::size_t base = (static_cast<std::size_t>(t) * k_hkv + g) * k_d;
                    k_h[base + (t % 32)] = ((t & 1) ? 1.0f : -1.0f) * 1000.0f;
                    v_h[base + (t % 32)] = ((t & 2) ? 1.0f : -1.0f) * 1000.0f;
                    for (int d = 32; d < 64; ++d) {
                        k_h[base + d] *= 1e-3f;
                        v_h[base + d] *= 1e-3f;
                    }
                }
            }
        }
        if (tc.subnormal) {
            for (int d = 0; d < k_d; ++d) {
                q_h[d] = 0.0f;
                if (tc.tokens > 1) q_h[static_cast<std::size_t>(k_hq) * k_d + d] = 1e-40f;
                k_h[d] = 0.0f;
                v_h[d] = 1e-40f;
            }
        }
        std::vector<float> gate_h;
        if (tc.gate) {
            gate_h = randn_bf16(rng, static_cast<std::size_t>(tc.tokens) * k_hq * k_d, 0.7);
        }

        const int n_vis0 = std::max(1, (pos0 + 1) / k_qsa_r);
        const int tb = std::min(tc.top_blocks, std::max(1, n_vis0 - 1));
        const int budget = tb * k_qsa_r;
        std::vector<int32_t> sel_h(static_cast<std::size_t>(tc.tokens) * tb);
        std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(tc.tokens));
        for (int ti = 0; ti < tc.tokens; ++ti) {
            const int ctx_mi = pos0 + ti + 1;
            const int n_vis = ctx_mi / k_qsa_r;
            std::vector<int> perm(static_cast<std::size_t>(n_vis));
            std::iota(perm.begin(), perm.end(), 0);
            std::vector<int> blks;
            blks.reserve(static_cast<std::size_t>(tb));
            for (int bi = 0; bi < tb; ++bi) {
                const int idx = (bi * 13 + ti * 3) % (n_vis - bi);
                const int blk = perm[static_cast<std::size_t>(idx)];
                std::swap(perm[static_cast<std::size_t>(idx)],
                          perm[static_cast<std::size_t>(n_vis - 1 - bi)]);
                sel_h[static_cast<std::size_t>(ti) * tb + bi] = blk;
                blks.push_back(blk);
            }
            if (ctx_mi <= budget) {
                sparse_keys[static_cast<std::size_t>(ti)].resize(static_cast<std::size_t>(ctx_mi));
                std::iota(sparse_keys[static_cast<std::size_t>(ti)].begin(),
                          sparse_keys[static_cast<std::size_t>(ti)].end(), 0);
            } else {
                for (int blk : blks) {
                    for (int r = 0; r < k_qsa_r; ++r) {
                        sparse_keys[static_cast<std::size_t>(ti)].push_back(blk * k_qsa_r + r);
                    }
                }
                for (int tok = n_vis * k_qsa_r; tok < ctx_mi; ++tok) {
                    sparse_keys[static_cast<std::size_t>(ti)].push_back(tok);
                }
            }
        }

        DeviceArray<uint16_t> d_q(to_bf16(q_h)), d_k(to_bf16(k_h)), d_v(to_bf16(v_h));
        DeviceArray<uint16_t> d_gate;
        if (tc.gate) d_gate = DeviceArray<uint16_t>(to_bf16(gate_h));
        DeviceArray<int32_t> d_sel(sel_h);

        const int num_pages = (tc.kv_len + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
        const int alloc_toks = num_pages * attn::k_kv_page_tokens;
        PackedKv kv_buf(kv::Format::int8, alloc_toks);
        DeviceArray<int32_t> d_bt;
        if (tc.paged) {
            std::vector<int32_t> bt(static_cast<std::size_t>(num_pages));
            for (int p = 0; p < num_pages; ++p) bt[static_cast<std::size_t>(p)] = num_pages - 1 - p;
            d_bt = DeviceArray<int32_t>(bt);
            attn::GqaPackKvPaged pk{};
            pk.format = kv::Format::int8;
            pk.k = d_k.get();
            pk.v = d_v.get();
            pk.tokens = tc.kv_len;
            pk.pos0 = 0;
            pk.block_table = d_bt.get();
            pk.max_pages = num_pages;
            pk.k_cache = kv_buf.k_cache;
            pk.v_cache = kv_buf.v_cache;
            pk.aux_cache = kv_buf.aux_cache;
            pk.k_page_stride_bytes =
                static_cast<int64_t>(attn::k_kv_page_tokens) * k_hkv * k_d;
            pk.v_page_stride_bytes = pk.k_page_stride_bytes;
            pk.aux_page_stride_bytes = static_cast<int64_t>(
                attn::gqa_aux_bytes(kv::Format::int8, attn::k_kv_page_tokens, k_hkv, k_d));
            pk.shape = k_shape;
            attn::gqa_pack_kv_paged(pk, gpu.stream.get());
        } else {
            kv_buf.pack(gpu, kv::Format::int8, d_k.get(), d_v.get(), tc.kv_len);
        }

        DeviceArray<uint16_t> d_out_i8(static_cast<std::size_t>(tc.tokens) * k_hq * k_d);
        DeviceArray<uint16_t> d_out_u8(static_cast<std::size_t>(tc.tokens) * k_hq * k_d);
        attn::GqaPrefill sp{};
        sp.q = d_q.get();
        sp.gate = tc.gate ? d_gate.get() : nullptr;
        sp.gate_head_stride = tc.gate ? k_d : 0;
        sp.gate_row_stride = tc.gate ? (k_hq * k_d) : 0;
        sp.format = kv::Format::int8;
        kv_buf.bind(sp);
        sp.tokens = tc.tokens;
        sp.pos0 = pos0;
        sp.kv_len = tc.kv_len;
        sp.selected_blocks = d_sel.get();
        sp.top_blocks = tb;
        sp.compress_ratio = k_qsa_r;
        sp.budget_tokens = tb * k_qsa_r;
        sp.shape = k_shape;
        if (tc.paged) {
            sp.block_table = d_bt.get();
            sp.max_pages = num_pages;
            sp.k_page_stride_bytes =
                static_cast<int64_t>(attn::k_kv_page_tokens) * k_hkv * k_d;
            sp.v_page_stride_bytes = sp.k_page_stride_bytes;
            sp.aux_page_stride_bytes = static_cast<int64_t>(
                attn::gqa_aux_bytes(kv::Format::int8, attn::k_kv_page_tokens, k_hkv, k_d));
        }

        sp.out = d_out_i8.get();
        sp.cc = 86;
        attn::gqa_prefill(sp, gpu.stream.get());

        sp.out = d_out_u8.get();
        sp.cc = 75;
        attn::gqa_prefill(sp, gpu.stream.get());
        gpu.sync();

        const auto got_i8 = bf16_download(d_out_i8);
        const auto got_u8 = bf16_download(d_out_u8);
        const std::vector<double> u8_d(got_u8.begin(), got_u8.end());
        const double rel_vs_u8 = rel_l2(got_i8, u8_d);
        const double cos_vs_u8 = cosine(got_i8, u8_d);
        const double u8_tol = tc.outliers ? 3.5e-2 : 1.0e-2;
        if (!(std::isfinite(rel_vs_u8) && rel_vs_u8 < u8_tol && cos_vs_u8 > 0.9995)) {
            std::fprintf(stderr,
                         "FAIL gqa_i8tc vs u8 kv=%d T=%d tb=%d paged=%d gate=%d out=%d sub=%d "
                         "rel_u8=%.6g cos_u8=%.6f got=(%.4f,%.4f,%.4f,%.4f) u8=(%.4f,%.4f,%.4f,%.4f)\n",
                         tc.kv_len, tc.tokens, tb, int(tc.paged), int(tc.gate), int(tc.outliers),
                         int(tc.subnormal), rel_vs_u8, cos_vs_u8, got_i8[0], got_i8[1], got_i8[2],
                         got_i8[3], got_u8[0], got_u8[1], got_u8[2], got_u8[3]);
            SEPPIA_TEST_CHECK(false);
        }

        if (tc.kv_len <= 2048) {
            const auto ref_fp64 =
                cpu_gqa_ref(q_h, k_h, v_h, tc.gate ? &gate_h : nullptr, k_d, k_hq * k_d,
                            tc.tokens, pos0, &sparse_keys);
            const double rel_vs_fp64 = rel_l2(got_i8, ref_fp64);
            const double cos_vs_fp64 = cosine(got_i8, ref_fp64);
            const double tol = tc.outliers ? 3.5e-2 : 1.0e-2;
            if (!(std::isfinite(rel_vs_fp64) && rel_vs_fp64 < tol && cos_vs_fp64 > 0.999)) {
                std::fprintf(stderr,
                             "FAIL gqa_i8tc kv=%d T=%d tb=%d paged=%d gate=%d out=%d rel_fp64=%.6g cos_fp64=%.6f rel_u8=%.6g\n",
                             tc.kv_len, tc.tokens, tb, int(tc.paged), int(tc.gate), int(tc.outliers),
                             rel_vs_fp64, cos_vs_fp64, rel_vs_u8);
                SEPPIA_TEST_CHECK(false);
            }
        }
    }

    attn::GqaPrefill probe{};
    int32_t dummy_sel = 0;
    int64_t dummy_pos = 0;
    probe.selected_blocks = &dummy_sel;
    probe.top_blocks = 16;
    probe.compress_ratio = 4;
    probe.shape = k_shape;
    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(probe, 129024));
    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(probe, 129025));
    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(probe, 1048576));
    probe.pos_dev = &dummy_pos;
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(probe, 129024));

    if (!fast) {
        constexpr int k_big_kv = 129028;
        constexpr int k_t = 4;
        PackedKv big_kv(kv::Format::int8, k_big_kv);
        big_kv.k_fp8.zero(gpu.stream.get());
        big_kv.v_fp8.zero(gpu.stream.get());
        big_kv.aux_i8.zero(gpu.stream.get());
        DeviceArray<uint16_t> d_q(std::vector<uint16_t>(static_cast<std::size_t>(k_t) * k_hq * k_d, 0));
        DeviceArray<int32_t> d_sel(std::vector<int32_t>(static_cast<std::size_t>(k_t) * 16, 0));
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_t) * k_hq * k_d);
        perf::state().reset_request();
        attn::GqaPrefill big{};
        big.q = d_q.get();
        big.format = kv::Format::int8;
        big_kv.bind(big);
        big.tokens = k_t;
        big.pos0 = k_big_kv - k_t;
        big.kv_len = k_big_kv;
        big.selected_blocks = d_sel.get();
        big.top_blocks = 16;
        big.compress_ratio = 4;
        big.budget_tokens = 64;
        big.out = d_out.get();
        big.shape = k_shape;
        big.cc = 86;
        attn::gqa_prefill(big, gpu.stream.get());
        gpu.sync();
        bool saw_fallback = false;
        for (const auto& [tag, cnt] : perf::state().snapshot_notes()) {
            if (tag == "gqa_i8tc_fallback" && cnt > 0) saw_fallback = true;
        }
        SEPPIA_TEST_CHECK(!saw_fallback);
    }
    std::printf("  gqa_prefill_sparse_i8tc_vs_fp64_oracle (fast=%d): PASS\n", int(fast));
}

void test_qsa_prefill_u16_gaussian_and_paged(const GpuContext& gpu, bool paged, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_m = 128;
    constexpr int k_nb = 2500;
    constexpr int k_tb = 512;
    constexpr int k_budget = k_tb * k_qsa_r;
    const int bpp = attn::k_kv_page_tokens / k_qsa_r;
    const int num_pages = (k_nb + bpp - 1) / bpp;
    const int alloc_blocks = num_pages * bpp;

    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.7);
    const auto pool_f = randn_bf16(rng, static_cast<std::size_t>(k_nb) * k_qsa_d, 0.7);
    std::vector<uint8_t> pool_fp8(static_cast<std::size_t>(alloc_blocks) * k_qsa_d, 0u);
    std::vector<std::array<double, k_qsa_d>> ref_pool(k_nb);
    std::vector<int32_t> bt(static_cast<std::size_t>(num_pages));
    for (int p = 0; p < num_pages; ++p) bt[static_cast<std::size_t>(p)] = paged ? (num_pages - 1 - p) : p;
    for (int b = 0; b < k_nb; ++b) {
        const int pb = bt[static_cast<std::size_t>(b / bpp)] * bpp + (b % bpp);
        for (int d = 0; d < k_qsa_d; ++d) {
            const uint8_t enc = f32_to_e4m3(pool_f[static_cast<std::size_t>(b) * k_qsa_d + d]);
            pool_fp8[static_cast<std::size_t>(pb) * k_qsa_d + d] = enc;
            ref_pool[b][d] = fp8_e4m3_to_f32(enc);
        }
    }

    const int64_t pos0 = static_cast<int64_t>(k_nb) * k_qsa_r - k_m;
    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
    DeviceArray<uint8_t> d_pool(pool_fp8);
    DeviceArray<int32_t> d_bt(bt);
    const std::size_t ws_b = static_cast<std::size_t>(k_m) * static_cast<std::size_t>((k_nb + 7) & ~7) * 2;
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_tb), d_cnt(k_m);

    auto s = make_qsa_select(d_q.get(), d_pool.get(), k_m, k_qsa_r, k_budget, static_cast<int>(pos0),
                             nullptr, k_nb, d_ws.get(), ws_b, d_sel.get(), d_cnt.get(), false);
    if (paged) {
        s.block_table = d_bt.get();
        s.max_pages = num_pages;
    }
    attn::qsa_index_select(s, gpu.stream.get());
    gpu.sync();

    const auto got_sel = d_sel.download(), got_cnt = d_cnt.download();
    double min_recall = 1.0;
    for (int mi : {0, 1, 63, 64, 127}) {
        const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r);
        SEPPIA_TEST_EQ(got_cnt[mi], k_tb);
        const int32_t* row = got_sel.data() + static_cast<std::size_t>(mi) * k_tb;
        for (int i = 0; i < k_tb; ++i) {
            SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
            if (i > 0) SEPPIA_TEST_CHECK(row[i - 1] < row[i]);
        }
        const auto scored = score_qsa_row(q_idx, ref_pool, mi, n_vis);
        std::vector<uint8_t> in_ref(static_cast<std::size_t>(n_vis), 0u);
        for (int i = 0; i < k_tb; ++i) in_ref[static_cast<std::size_t>(scored[i].second)] = 1u;
        int hits = 0;
        for (int i = 0; i < k_tb; ++i) hits += in_ref[static_cast<std::size_t>(row[i])];
        min_recall = std::min(min_recall, static_cast<double>(hits) / k_tb);
    }
    SEPPIA_TEST_CHECK(min_recall >= 0.96);
    std::printf("  qsa_prefill_u16_gaussian paged=%d: PASS (min_recall=%.4f)\n", int(paged), min_recall);
}

void test_gqa_sparse_softmax_tile_skip(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_kv = 1024;
    constexpr int k_t = 32;
    constexpr int k_pos0 = k_kv - k_t;
    constexpr int k_tb = 96;
    constexpr int k_budget = k_tb * k_qsa_r;

    auto q_h = randn_bf16(rng, static_cast<std::size_t>(k_t) * k_hq * k_d, 0.25);
    auto k_h = randn_bf16(rng, static_cast<std::size_t>(k_kv) * k_hkv * k_d, 0.25);
    auto v_h = randn_bf16(rng, static_cast<std::size_t>(k_kv) * k_hkv * k_d, 0.5);
    for (int t = 0; t < k_t; ++t) {
        for (int h = 0; h < k_hq; ++h) {
            for (int d = 0; d < 16; ++d) q_h[(static_cast<std::size_t>(t) * k_hq + h) * k_d + d] = 4.0f;
        }
    }
    for (int j = 0; j < 4; ++j) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < 16; ++d) k_h[(static_cast<std::size_t>(j) * k_hkv + g) * k_d + d] = 8.0f;
        }
    }

    std::vector<int32_t> sel_h(static_cast<std::size_t>(k_t) * k_tb);
    std::vector<std::vector<int>> sparse_keys(k_t);
    for (int ti = 0; ti < k_t; ++ti) {
        const int ctx_mi = k_pos0 + ti + 1;
        const int n_vis = ctx_mi / k_qsa_r;
        for (int bi = 0; bi < k_tb; ++bi) {
            const int blk = (bi < 8) ? bi : (8 + ((bi * 2 + (ti & 3)) % (n_vis - 8)));
            sel_h[static_cast<std::size_t>(ti) * k_tb + bi] = blk;
        }
        std::vector<int> blks(sel_h.begin() + static_cast<std::ptrdiff_t>(ti) * k_tb,
                              sel_h.begin() + static_cast<std::ptrdiff_t>(ti + 1) * k_tb);
        std::sort(blks.begin(), blks.end());
        blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
        for (int b : blks) {
            for (int r = 0; r < k_qsa_r; ++r) sparse_keys[ti].push_back(b * k_qsa_r + r);
        }
        for (int tok = n_vis * k_qsa_r; tok < ctx_mi; ++tok) sparse_keys[ti].push_back(tok);
    }

    DeviceArray<uint16_t> d_q(to_bf16(q_h)), d_k(to_bf16(k_h)), d_v(to_bf16(v_h)),
        d_out(static_cast<std::size_t>(k_t) * k_hq * k_d);
    DeviceArray<int32_t> d_sel(sel_h);
    PackedKv kv_buf(fmt, k_kv);
    kv_buf.pack(gpu, fmt, d_k.get(), d_v.get(), k_kv);

    attn::GqaPrefill sp{};
    sp.q = d_q.get(); sp.format = fmt; kv_buf.bind(sp);
    sp.tokens = k_t; sp.pos0 = k_pos0; sp.kv_len = k_kv;
    sp.selected_blocks = d_sel.get(); sp.top_blocks = k_tb;
    sp.compress_ratio = k_qsa_r; sp.budget_tokens = k_budget;
    sp.out = d_out.get(); sp.shape = k_shape;
    attn::gqa_prefill(sp, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_h, v_ref = v_h;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    const auto ref = cpu_gqa_ref(q_h, k_ref, v_ref, nullptr, k_d, k_hq * k_d, k_t, k_pos0, &sparse_keys);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref), cos = cosine(got, ref);
    std::printf("  gqa_sparse_tile_skip_%s: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), rel, cos);
    if (fmt == kv::Format::fp8) {
        SEPPIA_TEST_CHECK(rel < 0.035 && cos > 0.999);
    } else {
        SEPPIA_TEST_CHECK(rel < 1e-2 && cos > 0.9999);
    }
}

void test_qsa_wide_tree_paged_tie_parity(const GpuContext& gpu) {
    constexpr int k_n_blocks = 21105;
    constexpr int k_top_blocks = 512;
    constexpr int k_budget = k_top_blocks * k_qsa_r;
    constexpr int k_bpp = attn::k_kv_page_tokens / k_qsa_r;
    const int n_pages = (k_n_blocks + k_bpp - 1) / k_bpp;
    const int64_t pos0 = static_cast<int64_t>(k_n_blocks) * k_qsa_r;

    std::vector<int32_t> bt_h(static_cast<std::size_t>(n_pages));
    for (int i = 0; i < n_pages; ++i) bt_h[static_cast<std::size_t>(i)] = n_pages - 1 - i;

    std::vector<uint8_t> pool_h(static_cast<std::size_t>(n_pages) * k_bpp * k_qsa_d, 0u);
    std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(k_n_blocks));
    for (int b = 0; b < k_n_blocks; ++b) {
        ref_pool[static_cast<std::size_t>(b)].fill(0.0);
        float v = 0.0f;
        if (b < 12800 && (b % 64) == 7) {
            v = 4.0f;
        } else if ((b % 4) == 1) {
            v = 1.0f;
        }
        const uint8_t enc = f32_to_e4m3(v);
        const int lp = b / k_bpp;
        const int pb = bt_h[static_cast<std::size_t>(lp)] * k_bpp + (b % k_bpp);
        pool_h[static_cast<std::size_t>(pb) * k_qsa_d] = enc;
        ref_pool[static_cast<std::size_t>(b)][0] = fp8_e4m3_to_f32(enc);
    }

    DeviceArray<uint8_t> d_pool(pool_h);
    DeviceArray<int32_t> d_bt(bt_h);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

    for (const int m : {16, 48, 64, 96}) {
        std::vector<float> q_h(static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d, 0.0f);
        for (int mi = 0; mi < m; ++mi) {
            for (int h = 0; h < k_qsa_hq; ++h) {
                q_h[(static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d] = 1.0f;
            }
        }
        const auto scored = score_qsa_row(q_h, ref_pool, 0, k_n_blocks, 1);
        std::vector<int32_t> ref_ids(k_top_blocks);
        for (int i = 0; i < k_top_blocks; ++i) {
            ref_ids[static_cast<std::size_t>(i)] = scored[static_cast<std::size_t>(i)].second;
        }
        std::sort(ref_ids.begin(), ref_ids.end());

        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        const std::size_t ws_sel_b = attn::qsa_index_select_scratch_bytes(m, k_n_blocks);
        const std::size_t ws_slot_b = attn::qsa_index_select_slots_scratch_bytes(m, k_n_blocks);
        DeviceArray<uint8_t> d_ws_sel(ws_sel_b);
        DeviceArray<uint8_t> d_ws_slot(ws_slot_b);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * k_top_blocks);
        DeviceArray<int32_t> d_sel_slot(static_cast<std::size_t>(m) * k_top_blocks);

        attn::QsaIndexSelect sel_args =
            make_qsa_select(d_q.get(), d_pool.get(), m, k_qsa_r, k_budget, 0, d_pos.get(),
                            k_n_blocks, d_ws_sel.get(), ws_sel_b, d_sel.get(), nullptr, false);
        sel_args.tree_mode = true;
        sel_args.block_table = d_bt.get();
        sel_args.max_pages = n_pages;
        attn::qsa_index_select(sel_args, gpu.stream.get());

        kernels::SlotInput slot_h{};
        slot_h.slot_id = 0;
        slot_h.seq_tokens = static_cast<int32_t>(pos0);
        slot_h.draft_tokens = m - 1;
        slot_h.offset_rows = 0;
        DeviceArray<kernels::SlotInput> d_slots(std::vector<kernels::SlotInput>{slot_h});
        attn::QsaIndexSelectSlots slot_args{};
        slot_args.q_idx = d_q.get();
        slot_args.k_pool_fp8 = d_pool.get();
        slot_args.block_tables = d_bt.get();
        slot_args.max_pages_per_slot = n_pages;
        slot_args.slots_dev = d_slots.get();
        slot_args.bucket_slots = 1;
        slot_args.max_rows = m;
        slot_args.q_heads = k_qsa_hq;
        slot_args.head_dim = k_qsa_d;
        slot_args.compress_ratio = k_qsa_r;
        slot_args.budget_tokens = k_budget;
        slot_args.max_blocks = k_n_blocks;
        slot_args.read_only_verify = true;
        slot_args.scratch = d_ws_slot.get();
        slot_args.scratch_bytes = ws_slot_b;
        slot_args.selected_blocks = d_sel_slot.get();
        slot_args.selected_counts = nullptr;
        slot_args.sort_output = false;
        attn::qsa_index_select_slots(slot_args, gpu.stream.get());
        gpu.sync();

        const auto got_sel = d_sel.download();
        const auto got_slot = d_sel_slot.download();
        for (int mi = 0; mi < m; ++mi) {
            const std::size_t off = static_cast<std::size_t>(mi) * k_top_blocks;
            std::vector<int32_t> row_sel(
                got_sel.begin() + static_cast<std::ptrdiff_t>(off),
                got_sel.begin() + static_cast<std::ptrdiff_t>(off + k_top_blocks));
            std::vector<int32_t> row_slot(
                got_slot.begin() + static_cast<std::ptrdiff_t>(off),
                got_slot.begin() + static_cast<std::ptrdiff_t>(off + k_top_blocks));
            std::sort(row_sel.begin(), row_sel.end());
            std::sort(row_slot.begin(), row_slot.end());
            for (int i = 0; i < k_top_blocks; ++i) {
                SEPPIA_TEST_EQ(row_sel[static_cast<std::size_t>(i)],
                               row_slot[static_cast<std::size_t>(i)]);
                SEPPIA_TEST_EQ(row_sel[static_cast<std::size_t>(i)],
                               ref_ids[static_cast<std::size_t>(i)]);
            }
        }
        std::printf("  qsa_wide_tree_paged_tie_parity m=%d blocks=%d: PASS (bit-exact)\n", m,
                    k_n_blocks);
    }
}

void test_qsa_long_ctx_pos_dev_wide_select(GpuContext& gpu, int ctx_tokens, int m) {
    const int max_blocks = ctx_tokens / k_qsa_r;
    const int top_blocks = 512;
    const int budget_tokens = top_blocks * k_qsa_r;
    const int pos0 = ctx_tokens - m;
    const std::size_t q_elems = static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d;
    std::vector<float> q_h(q_elems, 0.0f);
    for (int r = 0; r < m; ++r) {
        for (int h = 0; h < k_qsa_hq; ++h) {
            q_h[(static_cast<std::size_t>(r) * k_qsa_hq + h) * k_qsa_d + 0] = 1.0f;
        }
    }
    constexpr uint8_t k_fp8_one = 0x38u;
    const std::size_t pool_elems = static_cast<std::size_t>(max_blocks) * k_qsa_d;
    std::vector<uint8_t> pool_h(pool_elems, 0u);
    std::vector<int> planted;
    planted.reserve(static_cast<std::size_t>(top_blocks));
    const int stride = std::max(1, (max_blocks - 64) / top_blocks);
    for (int i = 0; i < top_blocks; ++i) {
        const int b = 16 + i * stride;
        planted.push_back(b);
        pool_h[static_cast<std::size_t>(b) * k_qsa_d + 0] = k_fp8_one;
    }

    DeviceArray<uint16_t> d_q(to_bf16(q_h));
    DeviceArray<uint8_t> d_pool(pool_h);
    const std::vector<int64_t> pos_v = {static_cast<int64_t>(pos0)};
    DeviceArray<int64_t> d_pos(pos_v);
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * top_blocks);
    DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(m));

    const std::size_t full_ws_bytes = attn::qsa_index_select_scratch_bytes(m, max_blocks);
    const std::size_t score_bytes =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    DeviceArray<uint8_t> d_ws(full_ws_bytes);

    attn::QsaIndexSelect args{};
    args.q_idx = d_q.get();
    args.k_pool_fp8 = d_pool.get();
    args.m = m;
    args.q_heads = k_qsa_hq;
    args.head_dim = k_qsa_d;
    args.compress_ratio = k_qsa_r;
    args.budget_tokens = budget_tokens;
    args.pos0 = 0;
    args.pos_dev = d_pos.get();
    args.max_blocks = max_blocks;
    args.scratch = d_ws.get();
    args.scratch_bytes = score_bytes - 4096;
    args.selected_blocks = d_sel.get();
    args.selected_counts = d_cnt.get();
    SEPPIA_TEST_THROWS(attn::qsa_index_select(args, gpu.stream.get()), std::runtime_error);

    args.scratch_bytes = full_ws_bytes;
    attn::qsa_index_select(args, gpu.stream.get());
    gpu.sync();

    const auto sel_h = d_sel.download();
    const auto cnt_h = d_cnt.download();
    for (int r = 0; r < m; ++r) {
        SEPPIA_TEST_EQ(cnt_h[static_cast<std::size_t>(r)], top_blocks);
        std::vector<int32_t> row(sel_h.begin() + static_cast<std::ptrdiff_t>(r) * top_blocks,
                                 sel_h.begin() + static_cast<std::ptrdiff_t>(r + 1) * top_blocks);
        std::sort(row.begin(), row.end());
        SEPPIA_TEST_EQ(static_cast<int>(row.size()), top_blocks);
        for (int i = 0; i < top_blocks; ++i) {
            SEPPIA_TEST_EQ(row[static_cast<std::size_t>(i)], planted[static_cast<std::size_t>(i)]);
        }
    }
    std::printf("  qsa_long_ctx_pos_dev_wide_select (ctx=%d m=%d blocks=%d): OK\n", ctx_tokens, m,
                max_blocks);
}

void test_gqa_paged_seal_b2_and_wide_commit(GpuContext& gpu, uint64_t seed) {
    constexpr kv::Format k_fmt = kv::Format::seal2;
    constexpr int k_chunk0 = 2048;
    constexpr int k_chunk1 = 512;
    constexpr int k_wide = 48;
    constexpr int k_total = k_chunk0 + k_chunk1 + k_wide;
    const int n_pages = static_cast<int>(kv::blocks(k_fmt, k_total));

    Rng rng(seed);
    auto k_h = randn_bf16(rng, static_cast<std::size_t>(k_total) * k_hkv * k_d, 0.5);
    auto v_h = randn_bf16(rng, static_cast<std::size_t>(k_total) * k_hkv * k_d, 0.5);
    DeviceArray<uint16_t> d_k(to_bf16(k_h));
    DeviceArray<uint16_t> d_v(to_bf16(v_h));

    std::vector<int32_t> bt_h(static_cast<std::size_t>(n_pages));
    std::iota(bt_h.begin(), bt_h.end(), 0);
    DeviceArray<int32_t> d_bt(bt_h);

    SealBuffers ref(k_fmt, k_total);
    SealBuffers paged(k_fmt, k_total);
    const std::size_t tok_stride = static_cast<std::size_t>(k_hkv) * k_d;

    auto pack_ref = [&](int pos0, int toks) {
        attn::GqaPackKv pk{};
        pk.format = k_fmt;
        pk.k = d_k.get() + static_cast<std::size_t>(pos0) * tok_stride;
        pk.v = d_v.get() + static_cast<std::size_t>(pos0) * tok_stride;
        pk.tokens = toks;
        pk.pos0 = pos0;
        pk.k_cache = ref.k_cache.get();
        pk.v_cache = ref.v_cache.get();
        pk.aux_cache = ref.aux_cache.get();
        pk.k_sink = ref.k_sink.get();
        pk.v_sink = ref.v_sink.get();
        pk.k_win = ref.k_win.get();
        pk.v_win = ref.v_win.get();
        pk.shape = k_shape;
        attn::gqa_pack_kv(pk, gpu.stream.get());
    };
    auto pack_paged = [&](int pos0, int toks) {
        attn::GqaPackKvPaged pk{};
        pk.format = k_fmt;
        pk.k = d_k.get() + static_cast<std::size_t>(pos0) * tok_stride;
        pk.v = d_v.get() + static_cast<std::size_t>(pos0) * tok_stride;
        pk.tokens = toks;
        pk.pos0 = pos0;
        pk.block_table = d_bt.get();
        pk.max_pages = n_pages;
        pk.k_cache = paged.k_cache.get();
        pk.v_cache = paged.v_cache.get();
        pk.aux_cache = paged.aux_cache.get();
        pk.k_sink = paged.k_sink.get();
        pk.v_sink = paged.v_sink.get();
        pk.k_win = paged.k_win.get();
        pk.v_win = paged.v_win.get();
        pk.shape = k_shape;
        attn::gqa_pack_kv_paged(pk, gpu.stream.get());
    };

    pack_ref(0, k_chunk0);
    pack_ref(k_chunk0, k_chunk1);
    pack_paged(0, k_chunk0);
    pack_paged(k_chunk0, k_chunk1);
    gpu.sync();

    const int sealed_blks_01 = kv::seal_boundary(k_chunk0 + k_chunk1) / kv::k_seal_block_tokens;
    const std::size_t kb_01 =
        static_cast<std::size_t>(sealed_blks_01) * k_hkv * attn::gqa_seal_k_block_bytes(k_fmt, k_d);
    const std::size_t vb_01 =
        static_cast<std::size_t>(sealed_blks_01) * k_hkv * attn::gqa_seal_v_block_bytes(k_fmt, k_d);
    const std::size_t ab_01 =
        static_cast<std::size_t>(sealed_blks_01) * k_hkv * attn::gqa_seal_aux_block_bytes(k_d);
    const auto ref_k0 = ref.k_cache.download();
    const auto pg_k0 = paged.k_cache.download();
    const auto ref_v0 = ref.v_cache.download();
    const auto pg_v0 = paged.v_cache.download();
    const auto ref_a0 = ref.aux_cache.download();
    const auto pg_a0 = paged.aux_cache.download();
    SEPPIA_TEST_CHECK(std::equal(ref_k0.begin(), ref_k0.begin() + static_cast<std::ptrdiff_t>(kb_01),
                                 pg_k0.begin()));
    SEPPIA_TEST_CHECK(std::equal(ref_v0.begin(), ref_v0.begin() + static_cast<std::ptrdiff_t>(vb_01),
                                 pg_v0.begin()));
    SEPPIA_TEST_CHECK(std::equal(ref_a0.begin(), ref_a0.begin() + static_cast<std::ptrdiff_t>(ab_01),
                                 pg_a0.begin()));
    SEPPIA_TEST_CHECK(ref.k_sink.download() == paged.k_sink.download());
    SEPPIA_TEST_CHECK(ref.v_sink.download() == paged.v_sink.download());
    SEPPIA_TEST_CHECK(ref.k_win.download() == paged.k_win.download());
    SEPPIA_TEST_CHECK(ref.v_win.download() == paged.v_win.download());

    pack_ref(k_chunk0 + k_chunk1, k_wide);
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_wide) * 2 * k_hkv * k_d);
    const std::vector<kernels::SlotInput> slots_h = {kernels::SlotInput{
        .slot_id = 0,
        .token_id = 0,
        .seq_tokens = k_chunk0 + k_chunk1,
        .new_page_id = -1,
        .new_logical_page = -1,
        .draft_tokens = k_wide - 1,
        .offset_rows = 0,
    }};
    const std::vector<int32_t> acc_h = {k_wide};
    DeviceArray<kernels::SlotInput> d_slots(slots_h);
    DeviceArray<int32_t> d_acc(acc_h);

    attn::GqaPackKvSlots pks{};
    pks.format = k_fmt;
    pks.k = d_k.get() + static_cast<std::size_t>(k_chunk0 + k_chunk1) * tok_stride;
    pks.v = d_v.get() + static_cast<std::size_t>(k_chunk0 + k_chunk1) * tok_stride;
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = 1;
    pks.max_rows = k_wide;
    pks.block_tables = d_bt.get();
    pks.max_pages_per_slot = n_pages;
    pks.k_cache = paged.k_cache.get();
    pks.v_cache = paged.v_cache.get();
    pks.aux_cache = paged.aux_cache.get();
    pks.k_sink_base = paged.k_sink.get();
    pks.v_sink_base = paged.v_sink.get();
    pks.k_win_base = paged.k_win.get();
    pks.v_win_base = paged.v_win.get();
    pks.seal_kv_stash = d_stash.get();
    pks.shape = k_shape;
    attn::gqa_pack_kv_slots(pks, gpu.stream.get());

    attn::GqaSealStepSlots ss{};
    ss.format = k_fmt;
    ss.layers = 1;
    ss.slots_dev = d_slots.get();
    ss.slot_accepted_dev = d_acc.get();
    ss.bucket_slots = 1;
    ss.block_tables = d_bt.get();
    ss.max_pages_per_slot = n_pages;
    ss.k_cache[0] = paged.k_cache.get();
    ss.v_cache[0] = paged.v_cache.get();
    ss.aux_cache[0] = paged.aux_cache.get();
    ss.k_win_base[0] = paged.k_win.get();
    ss.v_win_base[0] = paged.v_win.get();
    ss.shape = k_shape;
    attn::gqa_seal_step_slots(ss, gpu.stream.get());

    attn::GqaSealCommitSlots sc{};
    sc.layers = 1;
    sc.slots_dev = d_slots.get();
    sc.slot_accepted_dev = d_acc.get();
    sc.bucket_slots = 1;
    sc.seal_kv_stash[0] = d_stash.get();
    sc.k_sink_base[0] = paged.k_sink.get();
    sc.v_sink_base[0] = paged.v_sink.get();
    sc.k_win_base[0] = paged.k_win.get();
    sc.v_win_base[0] = paged.v_win.get();
    sc.shape = k_shape;
    attn::gqa_seal_commit_slots(sc, gpu.stream.get());
    gpu.sync();

    const int sealed_blks_all = kv::seal_boundary(k_total) / kv::k_seal_block_tokens;
    const std::size_t kb_all =
        static_cast<std::size_t>(sealed_blks_all) * k_hkv * attn::gqa_seal_k_block_bytes(k_fmt, k_d);
    const std::size_t vb_all =
        static_cast<std::size_t>(sealed_blks_all) * k_hkv * attn::gqa_seal_v_block_bytes(k_fmt, k_d);
    const std::size_t ab_all =
        static_cast<std::size_t>(sealed_blks_all) * k_hkv * attn::gqa_seal_aux_block_bytes(k_d);
    const auto ref_k1 = ref.k_cache.download();
    const auto pg_k1 = paged.k_cache.download();
    const auto ref_v1 = ref.v_cache.download();
    const auto pg_v1 = paged.v_cache.download();
    const auto ref_a1 = ref.aux_cache.download();
    const auto pg_a1 = paged.aux_cache.download();
    SEPPIA_TEST_CHECK(std::equal(ref_k1.begin(), ref_k1.begin() + static_cast<std::ptrdiff_t>(kb_all),
                                 pg_k1.begin()));
    SEPPIA_TEST_CHECK(std::equal(ref_v1.begin(), ref_v1.begin() + static_cast<std::ptrdiff_t>(vb_all),
                                 pg_v1.begin()));
    SEPPIA_TEST_CHECK(std::equal(ref_a1.begin(), ref_a1.begin() + static_cast<std::ptrdiff_t>(ab_all),
                                 pg_a1.begin()));
    SEPPIA_TEST_CHECK(ref.k_sink.download() == paged.k_sink.download());
    SEPPIA_TEST_CHECK(ref.v_sink.download() == paged.v_sink.download());
    SEPPIA_TEST_CHECK(ref.k_win.download() == paged.k_win.download());
    SEPPIA_TEST_CHECK(ref.v_win.download() == paged.v_win.download());
    std::printf("  gqa_paged_seal_b2_and_wide_commit (total=%d wide=%d): bit-exact OK\n", k_total,
                k_wide);
}

void test_qsa_radix_tie_shortcircuit_deterministic(const GpuContext& gpu) {
    constexpr int k_n_blocks = 32768;
    constexpr int k_top = 512;
    constexpr int k_m = 1;
    constexpr int k_ratio = 1;

    auto run_case = [&](const char* tag, const std::vector<uint8_t>& pool_fp8,
                        const std::vector<uint16_t>& q_bf16, const std::vector<uint16_t>& qw_bf16,
                        const std::vector<int32_t>& expected_sorted, bool use_single_cta,
                        bool sort_output) {
        DeviceArray<uint8_t> d_pool(pool_fp8);
        DeviceArray<uint16_t> d_q(q_bf16);
        DeviceArray<uint16_t> d_qw(qw_bf16);
        const std::size_t score_b =
            static_cast<std::size_t>(k_m) * static_cast<std::size_t>(k_n_blocks) * sizeof(float);
        const std::size_t ws_b =
            use_single_cta ? score_b : attn::qsa_index_select_scratch_bytes(k_m, k_n_blocks);
        DeviceArray<uint8_t> d_ws(ws_b);
        DeviceArray<int32_t> d_sel(k_m * k_top), d_cnt(k_m);

        attn::QsaIndexSelect sel{};
        sel.q_idx = d_q.get();
        sel.k_pool_fp8 = d_pool.get();
        sel.m = k_m;
        sel.q_heads = 1;
        sel.head_dim = k_qsa_d;
        sel.compress_ratio = k_ratio;
        sel.budget_tokens = k_top * k_ratio;
        sel.pos0 = k_n_blocks - 1;
        sel.max_blocks = k_n_blocks;
        sel.scratch = d_ws.get();
        sel.scratch_bytes = ws_b;
        sel.selected_blocks = d_sel.get();
        sel.selected_counts = d_cnt.get();
        sel.sort_output = sort_output;
        sel.q_weights_bf16 = d_qw.get();
        sel.score_scale = 1.0f;
        attn::qsa_index_select(sel, gpu.stream.get());
        gpu.sync();

        const auto got_cnt = d_cnt.download();
        const auto got_sel = d_sel.download();
        SEPPIA_TEST_EQ(got_cnt[0], k_top);
        if (sort_output) {
            for (int i = 0; i < k_top; ++i) SEPPIA_TEST_EQ(got_sel[i], expected_sorted[i]);
        } else {
            std::vector<int32_t> exp_asc = expected_sorted;
            std::sort(exp_asc.begin(), exp_asc.end());
            for (int i = 0; i < k_top; ++i) SEPPIA_TEST_EQ(got_sel[i], exp_asc[i]);
        }
        std::printf("  qsa_radix_tie[%s] single=%d sort=%d: PASS\n", tag, int(use_single_cta),
                    int(sort_output));
    };

    const std::vector<uint16_t> q_unit = [&] {
        std::vector<uint16_t> q(k_qsa_d, 0u);
        q[0] = f32_to_bf16(1.0f);
        return q;
    }();
    const std::vector<uint16_t> qw_one{f32_to_bf16(1.0f)};
    const std::vector<uint16_t> qw_neg_one{f32_to_bf16(-1.0f)};
    const std::vector<uint16_t> qw_neg_inf{uint16_t{0xFF80u}};

    std::vector<int32_t> first_k(k_top);
    std::iota(first_k.begin(), first_k.end(), 0);

    for (bool single_cta : {true, false}) {
        for (bool sort_out : {true, false}) {
            {
                std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
                run_case("all_pos_zero", p, q_unit, qw_one, first_k, single_cta, sort_out);
                run_case("all_neg_zero", p, q_unit, qw_neg_one, first_k, single_cta, sort_out);
            }
            {
                std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
                const uint8_t e15 = f32_to_e4m3(1.5f);
                for (int b = 0; b < k_n_blocks; ++b) {
                    p[static_cast<std::size_t>(b) * k_qsa_d] = e15;
                }
                run_case("all_1p5", p, q_unit, qw_one, first_k, single_cta, sort_out);
                run_case("all_neg_inf", p, q_unit, qw_neg_inf, first_k, single_cta, sort_out);
            }
            {
                std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
                for (int b = 0; b < k_n_blocks; ++b) {
                    p[static_cast<std::size_t>(b) * k_qsa_d] = uint8_t{0x7Fu};
                }
                run_case("all_nan", p, q_unit, qw_one, first_k, single_cta, sort_out);
            }
        }
    }

    {
        std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
        const uint8_t e15 = f32_to_e4m3(1.5f);
        for (int b = 0; b < k_n_blocks; ++b) {
            p[static_cast<std::size_t>(b) * k_qsa_d] =
                (b < 500) ? uint8_t{0x7Fu} : ((b < 1000) ? uint8_t{0xFFu} : e15);
        }
        std::vector<int32_t> exp(k_top);
        std::iota(exp.begin(), exp.end(), 1000);
        for (bool single_cta : {true, false}) {
            run_case("mixed_nan", p, q_unit, qw_one, exp, single_cta, true);
        }

        constexpr int k_m8 = 8;
        std::vector<uint16_t> q8(static_cast<std::size_t>(k_m8) * k_qsa_d, 0u);
        std::vector<uint16_t> qw8(k_m8, f32_to_bf16(1.0f));
        for (int r = 0; r < k_m8; ++r) q8[static_cast<std::size_t>(r) * k_qsa_d] = f32_to_bf16(1.0f);
        DeviceArray<uint8_t> d_p8(p);
        DeviceArray<uint16_t> d_q8(q8), d_qw8(qw8);
        const std::size_t ws8 = attn::qsa_index_select_scratch_bytes(k_m8, k_n_blocks);
        DeviceArray<uint8_t> d_ws8(ws8);
        DeviceArray<int32_t> d_sel8(static_cast<std::size_t>(k_m8) * k_top), d_cnt8(k_m8);
        attn::QsaIndexSelect s8{};
        s8.q_idx = d_q8.get();
        s8.k_pool_fp8 = d_p8.get();
        s8.m = k_m8;
        s8.q_heads = 1;
        s8.head_dim = k_qsa_d;
        s8.compress_ratio = k_ratio;
        s8.budget_tokens = k_top * k_ratio;
        s8.pos0 = k_n_blocks - k_m8;
        s8.max_blocks = k_n_blocks;
        s8.scratch = d_ws8.get();
        s8.scratch_bytes = ws8;
        s8.selected_blocks = d_sel8.get();
        s8.selected_counts = d_cnt8.get();
        s8.sort_output = true;
        s8.q_weights_bf16 = d_qw8.get();
        s8.score_scale = 1.0f;
        attn::qsa_index_select(s8, gpu.stream.get());
        gpu.sync();
        const auto got8 = d_sel8.download();
        for (int r = 0; r < k_m8; ++r) {
            for (int i = 0; i < k_top; ++i) {
                SEPPIA_TEST_EQ(got8[static_cast<std::size_t>(r) * k_top + i], exp[i]);
            }
        }
        std::printf("  qsa_radix_tie[mixed_nan_m8_0x7f_0xff]: PASS\n");
    }

    {
        const uint8_t e15 = f32_to_e4m3(1.5f);
        auto run_nan_matrix = [&](const char* tag, int m_rows, uint8_t b0, uint8_t b1, uint8_t b2,
                                  uint8_t b3, bool single_cta) {
            std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
            for (int b = 0; b < k_n_blocks; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * k_qsa_d;
                if (b < 1000) {
                    p[off + 0] = b0;
                    p[off + 1] = b1;
                    p[off + 2] = b2;
                    p[off + 3] = b3;
                } else {
                    p[off + 0] = e15;
                    p[off + 1] = e15;
                    p[off + 2] = e15;
                    p[off + 3] = e15;
                }
            }
            std::vector<uint16_t> q_vec(static_cast<std::size_t>(m_rows) * k_qsa_d, 0u);
            const uint16_t one = f32_to_bf16(1.0f);
            for (int mi = 0; mi < m_rows; ++mi) {
                const std::size_t qoff = static_cast<std::size_t>(mi) * k_qsa_d;
                q_vec[qoff + 0] = one;
                q_vec[qoff + 1] = one;
                q_vec[qoff + 2] = one;
                q_vec[qoff + 3] = one;
            }
            std::vector<uint16_t> qw_vec(static_cast<std::size_t>(m_rows), one);
            DeviceArray<uint8_t> d_pool(p);
            DeviceArray<uint16_t> d_q(q_vec);
            DeviceArray<uint16_t> d_qw(qw_vec);
            const std::size_t score_b = static_cast<std::size_t>(m_rows) *
                                        static_cast<std::size_t>(k_n_blocks) * sizeof(float);
            const std::size_t ws_b =
                single_cta ? score_b : attn::qsa_index_select_scratch_bytes(m_rows, k_n_blocks);
            DeviceArray<uint8_t> d_ws(ws_b);
            DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m_rows) * k_top);
            DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(m_rows));

            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = d_pool.get();
            sel.m = m_rows;
            sel.q_heads = 1;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_ratio;
            sel.budget_tokens = k_top * k_ratio;
            sel.pos0 = k_n_blocks - 1;
            sel.max_blocks = k_n_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = ws_b;
            sel.selected_blocks = d_sel.get();
            sel.selected_counts = d_cnt.get();
            sel.sort_output = true;
            sel.q_weights_bf16 = d_qw.get();
            sel.score_scale = 1.0f;
            attn::qsa_index_select(sel, gpu.stream.get());
            gpu.sync();

            const auto got_cnt = d_cnt.download();
            const auto got_sel = d_sel.download();
            for (int mi = 0; mi < m_rows; ++mi) {
                SEPPIA_TEST_EQ(got_cnt[static_cast<std::size_t>(mi)], k_top);
                const std::size_t base = static_cast<std::size_t>(mi) * k_top;
                for (int i = 0; i < k_top; ++i) {
                    SEPPIA_TEST_EQ(got_sel[base + static_cast<std::size_t>(i)], 1000 + i);
                }
            }
            std::printf("  qsa_radix_tie[%s] m=%d single=%d: PASS\n", tag, m_rows,
                        int(single_cta));
        };
        struct NanQuad {
            const char* name;
            uint8_t b0;
            uint8_t b1;
            uint8_t b2;
            uint8_t b3;
        };
        const NanQuad quads[] = {
            {"qnan_pos_pair", 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu},
            {"qnan_neg_pair", 0xFFu, 0xFFu, 0xFFu, 0xFFu},
            {"asym_nan_lo_pos", 0x7Fu, e15, e15, e15},
            {"asym_nan_hi_pos", e15, 0x7Fu, e15, e15},
            {"asym_nan_lo_neg", e15, e15, 0xFFu, e15},
            {"asym_nan_hi_neg", e15, e15, e15, 0xFFu},
        };
        for (int m_rows : {1, 8, 64}) {
            for (const auto& qd : quads) {
                run_nan_matrix(qd.name, m_rows, qd.b0, qd.b1, qd.b2, qd.b3, m_rows == 1);
            }
        }
    }

    for (int eq_cnt : {1023, 1024, 1025}) {
        std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
        const uint8_t e4 = f32_to_e4m3(4.0f);
        const uint8_t e2 = f32_to_e4m3(2.0f);
        const uint8_t e05 = f32_to_e4m3(0.5f);
        const int n_gt = 300;
        for (int b = 0; b < k_n_blocks; ++b) {
            uint8_t enc = e05;
            if (b >= 20000 && b < 20000 + n_gt) enc = e4;
            else if (b >= 5000 && b < 5000 + eq_cnt) enc = e2;
            p[static_cast<std::size_t>(b) * k_qsa_d] = enc;
        }
        std::vector<int32_t> exp;
        exp.reserve(k_top);
        for (int i = 0; i < n_gt; ++i) exp.push_back(20000 + i);
        for (int i = 0; i < k_top - n_gt; ++i) exp.push_back(5000 + i);
        const std::string tag = "boundary_eq_" + std::to_string(eq_cnt);
        for (bool single_cta : {true, false}) {
            run_case(tag.c_str(), p, q_unit, qw_one, exp, single_cta, true);
        }
    }

    for (int shift_case = 0; shift_case < 2; ++shift_case) {
        std::vector<uint16_t> q_fine(k_qsa_d, 0u);
        q_fine[0] = f32_to_bf16(1.0f);
        q_fine[1] = f32_to_bf16(shift_case == 0 ? 0.00390625f : 0.03125f);
        const uint8_t e4 = f32_to_e4m3(4.0f);
        const uint8_t e1 = f32_to_e4m3(1.0f);
        const uint8_t e_eps = f32_to_e4m3(0.015625f);
        std::vector<uint8_t> p(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
        const int n_gt = 300;
        const int n_hi_in_bin = 200;
        for (int b = 0; b < k_n_blocks; ++b) {
            if (b >= 25000 && b < 25000 + n_gt) {
                p[static_cast<std::size_t>(b) * k_qsa_d] = e4;
            } else if (b >= 30000 && b < 30000 + n_hi_in_bin) {
                p[static_cast<std::size_t>(b) * k_qsa_d] = e1;
                p[static_cast<std::size_t>(b) * k_qsa_d + 1] = e_eps;
            } else {
                p[static_cast<std::size_t>(b) * k_qsa_d] = e1;
            }
        }
        std::vector<int32_t> exp;
        exp.reserve(k_top);
        for (int i = 0; i < n_gt; ++i) exp.push_back(25000 + i);
        for (int i = 0; i < n_hi_in_bin; ++i) exp.push_back(30000 + i);
        for (int i = 0; i < k_top - n_gt - n_hi_in_bin; ++i) exp.push_back(i);
        const char* tag = (shift_case == 0) ? "same_bin12_low10_diff" : "same_bin12_mid10_diff";
        for (bool single_cta : {true, false}) {
            run_case(tag, p, q_fine, qw_one, exp, single_cta, true);
        }
    }
}

void test_gqa_head_dim_128_and_swa(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_d128 = 128;
    constexpr int k_hq32 = 32;
    constexpr int k_hkv2 = 2;
    constexpr int k_gqa16 = k_hq32 / k_hkv2;
    constexpr int k_gate_rs = 8704;
    constexpr int k_gate_off = 4608;
    constexpr attn::GqaShape k_shape128{.q_heads = k_hq32, .kv_heads = k_hkv2, .head_dim = k_d128};

    auto cpu_ref_128 = [&](const std::vector<float>& q, const std::vector<float>& k,
                           const std::vector<float>& v, const std::vector<float>* gate_full,
                           int tokens, int pos0, int window) -> std::vector<double> {
        const double scale = 1.0 / std::sqrt(static_cast<double>(k_d128));
        std::vector<double> out(static_cast<std::size_t>(tokens) * k_hq32 * k_d128, 0.0);
        for (int ti = 0; ti < tokens; ++ti) {
            const int ctx = pos0 + ti + 1;
            const int k_lo = (window > 0 && ctx > window) ? (ctx - window) : 0;
            for (int hq = 0; hq < k_hq32; ++hq) {
                const int g = hq / k_gqa16;
                const std::size_t q_off = (static_cast<std::size_t>(ti) * k_hq32 + hq) * k_d128;
                double mx = -1e300;
                std::vector<double> logits(static_cast<std::size_t>(ctx - k_lo), 0.0);
                for (int ki = k_lo; ki < ctx; ++ki) {
                    const std::size_t k_off = (static_cast<std::size_t>(ki) * k_hkv2 + g) * k_d128;
                    double dot = 0.0;
                    for (int d = 0; d < k_d128; ++d) {
                        dot += static_cast<double>(q[q_off + d]) * k[k_off + d];
                    }
                    logits[static_cast<std::size_t>(ki - k_lo)] = dot * scale;
                    mx = std::max(mx, logits[static_cast<std::size_t>(ki - k_lo)]);
                }
                double l = 0.0;
                std::vector<double> probs(logits.size(), 0.0);
                for (std::size_t j = 0; j < logits.size(); ++j) {
                    probs[j] = std::exp(logits[j] - mx);
                    l += probs[j];
                }
                const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
                for (int d = 0; d < k_d128; ++d) {
                    double acc = 0.0;
                    for (int ki = k_lo; ki < ctx; ++ki) {
                        acc += probs[static_cast<std::size_t>(ki - k_lo)] *
                               v[(static_cast<std::size_t>(ki) * k_hkv2 + g) * k_d128 + d];
                    }
                    double val = acc * inv_l;
                    if (gate_full != nullptr) {
                        val *= sigmoid_f64((*gate_full)[static_cast<std::size_t>(ti) * k_gate_rs +
                                                        k_gate_off +
                                                        static_cast<std::size_t>(hq) * k_d128 + d]);
                    }
                    out[q_off + d] = val;
                }
            }
        }
        return out;
    };

    for (kv::Format fmt :
         {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
          kv::Format::seal2}) {
        constexpr int k_ctx = 540;
        const auto q_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hq32 * k_d128, 0.5);
        const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv2 * k_d128, 0.5);
        const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv2 * k_d128, 0.5);
        const auto qkvg_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_gate_rs, 0.7);
        DeviceArray<uint16_t> d_q(to_bf16(q_all)), d_k(to_bf16(k_all)), d_v(to_bf16(v_all)),
            d_qkvg(to_bf16(qkvg_all)), d_out(static_cast<std::size_t>(k_ctx) * k_hq32 * k_d128);

        const std::size_t kb = attn::gqa_k_bytes(fmt, k_ctx, k_hkv2, k_d128);
        const std::size_t vb = attn::gqa_v_bytes(fmt, k_ctx, k_hkv2, k_d128);
        const std::size_t ab = attn::gqa_aux_bytes(fmt, k_ctx, k_hkv2, k_d128);
        const std::size_t sb_sink = kv::is_sealed(fmt) ? attn::gqa_seal_sink_bytes(k_hkv2, k_d128) : 0;
        const std::size_t sb_win = kv::is_sealed(fmt) ? attn::gqa_seal_win_bytes(k_hkv2, k_d128) : 0;
        DeviceArray<uint8_t> d_kc(std::max<std::size_t>(kb, 1)), d_vc(std::max<std::size_t>(vb, 1)),
            d_ac(std::max<std::size_t>(ab, 1)), d_ks(std::max<std::size_t>(sb_sink, 1)),
            d_vs(std::max<std::size_t>(sb_sink, 1)), d_kw(std::max<std::size_t>(sb_win, 1)),
            d_vw(std::max<std::size_t>(sb_win, 1));

        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_k.get();
        pk.v = d_v.get();
        pk.tokens = k_ctx;
        pk.shape = k_shape128;
        pk.k_cache = d_kc.get();
        pk.v_cache = d_vc.get();
        pk.aux_cache = ab > 0 ? d_ac.get() : nullptr;
        pk.k_sink = sb_sink > 0 ? d_ks.get() : nullptr;
        pk.v_sink = sb_sink > 0 ? d_vs.get() : nullptr;
        pk.k_win = sb_win > 0 ? d_kw.get() : nullptr;
        pk.v_win = sb_win > 0 ? d_vw.get() : nullptr;
        attn::gqa_pack_kv(pk, gpu.stream.get());

        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = d_qkvg.get() + k_gate_off;
        pre.gate_head_stride = k_d128;
        pre.gate_row_stride = k_gate_rs;
        pre.format = fmt;
        pre.k_cache = pk.k_cache;
        pre.v_cache = pk.v_cache;
        pre.aux_cache = pk.aux_cache;
        pre.k_sink = pk.k_sink;
        pre.v_sink = pk.v_sink;
        pre.k_win = pk.k_win;
        pre.v_win = pk.v_win;
        pre.tokens = k_ctx;
        pre.kv_len = k_ctx;
        pre.out = d_out.get();
        pre.shape = k_shape128;
        attn::gqa_prefill(pre, gpu.stream.get());
        gpu.sync();

        auto k_ref = k_all;
        auto v_ref = v_all;
        quantize_fp8_ref(fmt, k_ref, v_ref, k_d128);
        const auto ref_pre = cpu_ref_128(q_all, k_ref, v_ref, &qkvg_all, k_ctx, 0, 0);
        const auto got_pre = bf16_download(d_out);
        const double pre_rel = rel_l2(got_pre, ref_pre);
        const double pre_cos = cosine(got_pre, ref_pre);
        std::printf("  gqa_d128_%s prefill: rel=%.5f cos=%.6f\n",
                    std::string(kv::name_of(fmt)).c_str(), pre_rel, pre_cos);
        check_gqa_accuracy(fmt, pre_rel, pre_cos);

        for (int m_dec : {1, 8}) {
            const int dec_pos0 = k_ctx - m_dec;
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m_dec, k_shape128);
            DeviceArray<uint8_t> d_sc(sc_b);
            DeviceArray<uint16_t> d_dec_out(static_cast<std::size_t>(m_dec) * k_hq32 * k_d128);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});
            attn::GqaDecode dec{};
            dec.q = d_q.get() + static_cast<std::size_t>(dec_pos0) * k_hq32 * k_d128;
            dec.gate = d_qkvg.get() + static_cast<std::size_t>(dec_pos0) * k_gate_rs + k_gate_off;
            dec.gate_head_stride = k_d128;
            dec.gate_row_stride = k_gate_rs;
            dec.m = m_dec;
            dec.format = fmt;
            dec.k_cache = pk.k_cache;
            dec.v_cache = pk.v_cache;
            dec.aux_cache = pk.aux_cache;
            dec.k_sink = pk.k_sink;
            dec.v_sink = pk.v_sink;
            dec.k_win = pk.k_win;
            dec.v_win = pk.v_win;
            dec.pos_dev = d_pos.get();
            dec.max_ctx_tokens = k_ctx;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_dec_out.get();
            dec.shape = k_shape128;
            attn::gqa_decode(dec, gpu.stream.get());
            gpu.sync();

            const std::size_t off = static_cast<std::size_t>(dec_pos0) * k_hq32 * k_d128;
            const std::vector<double> ref_dec(ref_pre.begin() + static_cast<std::ptrdiff_t>(off),
                                              ref_pre.end());
            const auto got_dec = bf16_download(d_dec_out);
            check_gqa_accuracy(fmt, rel_l2(got_dec, ref_dec), cosine(got_dec, ref_dec));
        }
        std::printf("  gqa_d128_gqa16_gate8704_%s (prefill + dec m=1/8): PASS\n",
                    std::string(kv::name_of(fmt)).c_str());
    }

    constexpr int k_win = 2048;
    constexpr int k_long_ctx = 4112;
    const auto k_long = randn_bf16(rng, static_cast<std::size_t>(k_long_ctx) * k_hkv2 * k_d128, 0.4);
    const auto v_long = randn_bf16(rng, static_cast<std::size_t>(k_long_ctx) * k_hkv2 * k_d128, 0.4);
    const auto q_long = randn_bf16(rng, static_cast<std::size_t>(k_long_ctx) * k_hq32 * k_d128, 0.4);
    const auto gate_long = randn_bf16(rng, static_cast<std::size_t>(k_long_ctx) * k_gate_rs, 0.7);
    const auto k_long_bf = to_bf16(k_long);
    const auto v_long_bf = to_bf16(v_long);
    const auto q_long_bf = to_bf16(q_long);
    const auto gate_long_bf = to_bf16(gate_long);

    {
        constexpr int k_pf_n = 2300;
        DeviceArray<uint16_t> d_k(std::vector<uint16_t>(
            k_long_bf.begin(), k_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pf_n) * k_hkv2 * k_d128));
        DeviceArray<uint16_t> d_v(std::vector<uint16_t>(
            v_long_bf.begin(), v_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pf_n) * k_hkv2 * k_d128));
        DeviceArray<uint16_t> d_q(std::vector<uint16_t>(
            q_long_bf.begin(), q_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pf_n) * k_hq32 * k_d128));
        DeviceArray<uint16_t> d_g(std::vector<uint16_t>(
            gate_long_bf.begin(), gate_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pf_n) * k_gate_rs));
        DeviceArray<uint16_t> d_o(static_cast<std::size_t>(k_pf_n) * k_hq32 * k_d128);
        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = d_g.get() + k_gate_off;
        pre.gate_head_stride = k_d128;
        pre.gate_row_stride = k_gate_rs;
        pre.format = kv::Format::bf16;
        pre.k_cache = d_k.get();
        pre.v_cache = d_v.get();
        pre.tokens = k_pf_n;
        pre.kv_len = k_pf_n;
        pre.window = k_win;
        pre.out = d_o.get();
        pre.shape = k_shape128;
        attn::gqa_prefill(pre, gpu.stream.get());
        gpu.sync();
        const auto got = bf16_download(d_o);
        for (int ti : {0, 2047, 2048, 2299}) {
            const std::vector<float> qt(
                q_long.begin() + static_cast<std::ptrdiff_t>(ti) * k_hq32 * k_d128,
                q_long.begin() + static_cast<std::ptrdiff_t>(ti + 1) * k_hq32 * k_d128);
            const std::vector<float> gt(
                gate_long.begin() + static_cast<std::ptrdiff_t>(ti) * k_gate_rs,
                gate_long.begin() + static_cast<std::ptrdiff_t>(ti + 1) * k_gate_rs);
            const auto ref = cpu_ref_128(qt, k_long, v_long, &gt, 1, ti, k_win);
            const std::vector<float> got_t(
                got.begin() + static_cast<std::ptrdiff_t>(ti) * k_hq32 * k_d128,
                got.begin() + static_cast<std::ptrdiff_t>(ti + 1) * k_hq32 * k_d128);
            check_gqa_accuracy(kv::Format::bf16, rel_l2(got_t, ref), cosine(got_t, ref));
        }
    }

    for (int pos : {2047, 2048, 4096}) {
        const int ctx = pos + 1;
        std::vector<uint16_t> ring_k(static_cast<std::size_t>(k_win) * k_hkv2 * k_d128, 0u);
        std::vector<uint16_t> ring_v(static_cast<std::size_t>(k_win) * k_hkv2 * k_d128, 0u);
        const int k_lo = std::max(0, ctx - k_win);
        for (int ki = k_lo; ki < ctx; ++ki) {
            const int rs = ki % k_win;
            const std::size_t src_off = static_cast<std::size_t>(ki) * k_hkv2 * k_d128;
            const std::size_t dst_off = static_cast<std::size_t>(rs) * k_hkv2 * k_d128;
            std::copy_n(k_long_bf.data() + src_off, k_hkv2 * k_d128, ring_k.data() + dst_off);
            std::copy_n(v_long_bf.data() + src_off, k_hkv2 * k_d128, ring_v.data() + dst_off);
        }
        DeviceArray<uint16_t> d_rk(ring_k), d_rv(ring_v);
        DeviceArray<uint16_t> d_q(std::vector<uint16_t>(
            q_long_bf.begin() + static_cast<std::ptrdiff_t>(pos) * k_hq32 * k_d128,
            q_long_bf.begin() + static_cast<std::ptrdiff_t>(pos + 1) * k_hq32 * k_d128));
        DeviceArray<uint16_t> d_g(std::vector<uint16_t>(
            gate_long_bf.begin() + static_cast<std::ptrdiff_t>(pos) * k_gate_rs,
            gate_long_bf.begin() + static_cast<std::ptrdiff_t>(pos + 1) * k_gate_rs));
        DeviceArray<uint16_t> d_o(k_hq32 * k_d128);
        const std::size_t sc_b = attn::gqa_decode_scratch_bytes(1, k_shape128);
        DeviceArray<uint8_t> d_sc(sc_b);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos});

        attn::GqaDecode dec{};
        dec.q = d_q.get();
        dec.gate = d_g.get() + k_gate_off;
        dec.gate_head_stride = k_d128;
        dec.gate_row_stride = k_gate_rs;
        dec.m = 1;
        dec.format = kv::Format::bf16;
        dec.k_cache = d_rk.get();
        dec.v_cache = d_rv.get();
        dec.pos_dev = d_pos.get();
        dec.max_ctx_tokens = ctx;
        dec.window = k_win;
        dec.scratch = d_sc.get();
        dec.scratch_bytes = sc_b;
        dec.out = d_o.get();
        dec.shape = k_shape128;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        const std::vector<float> qt(
            q_long.begin() + static_cast<std::ptrdiff_t>(pos) * k_hq32 * k_d128,
            q_long.begin() + static_cast<std::ptrdiff_t>(pos + 1) * k_hq32 * k_d128);
        const std::vector<float> gt(
            gate_long.begin() + static_cast<std::ptrdiff_t>(pos) * k_gate_rs,
            gate_long.begin() + static_cast<std::ptrdiff_t>(pos + 1) * k_gate_rs);
        const auto ref = cpu_ref_128(qt, k_long, v_long, &gt, 1, pos, k_win);
        const auto got = bf16_download(d_o);
        check_gqa_accuracy(kv::Format::bf16, rel_l2(got, ref), cosine(got, ref));
    }

    for (int m_ver : {8, 16}) {
        constexpr int k_pos0 = 4096;
        constexpr int k_prefix = k_win - 1;
        const int stage_len = k_prefix + m_ver;
        std::vector<uint16_t> st_k(static_cast<std::size_t>(stage_len) * k_hkv2 * k_d128);
        std::vector<uint16_t> st_v(static_cast<std::size_t>(stage_len) * k_hkv2 * k_d128);
        const int src0 = k_pos0 - k_prefix;
        std::copy_n(k_long_bf.data() + static_cast<std::size_t>(src0) * k_hkv2 * k_d128,
                    static_cast<std::size_t>(stage_len) * k_hkv2 * k_d128, st_k.data());
        std::copy_n(v_long_bf.data() + static_cast<std::size_t>(src0) * k_hkv2 * k_d128,
                    static_cast<std::size_t>(stage_len) * k_hkv2 * k_d128, st_v.data());
        DeviceArray<uint16_t> d_sk(st_k), d_sv(st_v);
        DeviceArray<uint16_t> d_q(std::vector<uint16_t>(
            q_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pos0) * k_hq32 * k_d128,
            q_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pos0 + m_ver) * k_hq32 * k_d128));
        DeviceArray<uint16_t> d_g(std::vector<uint16_t>(
            gate_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pos0) * k_gate_rs,
            gate_long_bf.begin() + static_cast<std::ptrdiff_t>(k_pos0 + m_ver) * k_gate_rs));
        DeviceArray<uint16_t> d_o(static_cast<std::size_t>(m_ver) * k_hq32 * k_d128);

        if (m_ver <= attn::k_gqa_max_m) {
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m_ver, k_shape128);
            DeviceArray<uint8_t> d_sc(sc_b);
            attn::GqaDecode dec{};
            dec.q = d_q.get();
            dec.gate = d_g.get() + k_gate_off;
            dec.gate_head_stride = k_d128;
            dec.gate_row_stride = k_gate_rs;
            dec.m = m_ver;
            dec.format = kv::Format::bf16;
            dec.k_cache = d_sk.get();
            dec.v_cache = d_sv.get();
            dec.pos0 = k_prefix;
            dec.max_ctx_tokens = stage_len;
            dec.window = k_win;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_o.get();
            dec.shape = k_shape128;
            attn::gqa_decode(dec, gpu.stream.get());
        } else {
            attn::GqaPrefill pre{};
            pre.q = d_q.get();
            pre.gate = d_g.get() + k_gate_off;
            pre.gate_head_stride = k_d128;
            pre.gate_row_stride = k_gate_rs;
            pre.format = kv::Format::bf16;
            pre.k_cache = d_sk.get();
            pre.v_cache = d_sv.get();
            pre.tokens = m_ver;
            pre.pos0 = k_prefix;
            pre.kv_len = stage_len;
            pre.window = k_win;
            pre.out = d_o.get();
            pre.shape = k_shape128;
            attn::gqa_prefill(pre, gpu.stream.get());
        }
        gpu.sync();

        const std::vector<float> qt(
            q_long.begin() + static_cast<std::ptrdiff_t>(k_pos0) * k_hq32 * k_d128,
            q_long.begin() + static_cast<std::ptrdiff_t>(k_pos0 + m_ver) * k_hq32 * k_d128);
        const std::vector<float> gt(
            gate_long.begin() + static_cast<std::ptrdiff_t>(k_pos0) * k_gate_rs,
            gate_long.begin() + static_cast<std::ptrdiff_t>(k_pos0 + m_ver) * k_gate_rs);
        const auto ref = cpu_ref_128(qt, k_long, v_long, &gt, m_ver, k_pos0, k_win);
        const auto got = bf16_download(d_o);
        check_gqa_accuracy(kv::Format::bf16, rel_l2(got, ref), cosine(got, ref));
    }

    for (int m_per_slot : {1, 4}) {
        const int n_slots = (m_per_slot == 1) ? 16 : 4;
        const int max_rows = n_slots * m_per_slot;
        const int64_t slot_elems = static_cast<int64_t>(k_win) * k_hkv2 * k_d128;
        const int64_t slot_stride_bytes = slot_elems * static_cast<int64_t>(sizeof(uint16_t));
        std::vector<uint16_t> rings_k(static_cast<std::size_t>(n_slots) * slot_elems, 0u);
        std::vector<uint16_t> rings_v(static_cast<std::size_t>(n_slots) * slot_elems, 0u);
        std::vector<kernels::SlotInput> h_slots(static_cast<std::size_t>(n_slots));
        std::vector<uint16_t> h_q(static_cast<std::size_t>(max_rows) * k_hq32 * k_d128);
        std::vector<uint16_t> h_g(static_cast<std::size_t>(max_rows) * k_gate_rs);
        std::vector<double> ref_all(static_cast<std::size_t>(max_rows) * k_hq32 * k_d128, 0.0);

        for (int s = 0; s < n_slots; ++s) {
            const int pos0 = (s % 4 == 0) ? (37 + s * 5)
                             : (s % 4 == 1) ? 2046
                             : (s % 4 == 2) ? 2048
                                            : (3900 + s * 7);
            const int ctx_end = pos0 + m_per_slot;
            const int k_lo = std::max(0, ctx_end - k_win);
            for (int ki = k_lo; ki < ctx_end; ++ki) {
                const int rs = ki % k_win;
                const std::size_t src_off = static_cast<std::size_t>(ki) * k_hkv2 * k_d128;
                const std::size_t dst_off =
                    static_cast<std::size_t>(s) * slot_elems + static_cast<std::size_t>(rs) * k_hkv2 * k_d128;
                std::copy_n(k_long_bf.data() + src_off, k_hkv2 * k_d128, rings_k.data() + dst_off);
                std::copy_n(v_long_bf.data() + src_off, k_hkv2 * k_d128, rings_v.data() + dst_off);
            }
            kernels::SlotInput si{};
            si.slot_id = s;
            si.seq_tokens = pos0;
            si.offset_rows = s * m_per_slot;
            si.draft_tokens = m_per_slot - 1;
            h_slots[static_cast<std::size_t>(s)] = si;
            std::copy_n(q_long_bf.data() + static_cast<std::size_t>(pos0) * k_hq32 * k_d128,
                        static_cast<std::size_t>(m_per_slot) * k_hq32 * k_d128,
                        h_q.data() + static_cast<std::size_t>(s * m_per_slot) * k_hq32 * k_d128);
            std::copy_n(gate_long_bf.data() + static_cast<std::size_t>(pos0) * k_gate_rs,
                        static_cast<std::size_t>(m_per_slot) * k_gate_rs,
                        h_g.data() + static_cast<std::size_t>(s * m_per_slot) * k_gate_rs);

            const std::vector<float> qt(
                q_long.begin() + static_cast<std::ptrdiff_t>(pos0) * k_hq32 * k_d128,
                q_long.begin() + static_cast<std::ptrdiff_t>(pos0 + m_per_slot) * k_hq32 * k_d128);
            const std::vector<float> gt(
                gate_long.begin() + static_cast<std::ptrdiff_t>(pos0) * k_gate_rs,
                gate_long.begin() + static_cast<std::ptrdiff_t>(pos0 + m_per_slot) * k_gate_rs);
            const auto ref_s = cpu_ref_128(qt, k_long, v_long, &gt, m_per_slot, pos0, k_win);
            std::copy(ref_s.begin(), ref_s.end(),
                      ref_all.begin() +
                          static_cast<std::ptrdiff_t>(s * m_per_slot) * k_hq32 * k_d128);
        }

        DeviceArray<uint16_t> d_rk(rings_k), d_rv(rings_v), d_q(h_q), d_g(h_g),
            d_o(static_cast<std::size_t>(max_rows) * k_hq32 * k_d128);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        const std::size_t sc_b = attn::gqa_decode_paged_scratch_bytes(max_rows, k_shape128);
        DeviceArray<uint8_t> d_sc(sc_b);

        attn::GqaDecodePaged dp{};
        dp.format = kv::Format::bf16;
        dp.q = d_q.get();
        dp.gate = d_g.get() + k_gate_off;
        dp.gate_head_stride = k_d128;
        dp.gate_row_stride = k_gate_rs;
        dp.out = d_o.get();
        dp.k_cache = d_rk.get();
        dp.v_cache = d_rv.get();
        dp.slots_dev = d_slots.get();
        dp.bucket_slots = n_slots;
        dp.max_rows = max_rows;
        dp.window = k_win;
        dp.ring_slot_stride_bytes = slot_stride_bytes;
        dp.scratch = d_sc.get();
        dp.scratch_bytes = sc_b;
        dp.shape = k_shape128;
        attn::gqa_decode_paged(dp, gpu.stream.get());
        gpu.sync();

        const auto got = bf16_download(d_o);
        check_gqa_accuracy(kv::Format::bf16, rel_l2(got, ref_all), cosine(got, ref_all));
        std::printf("  gqa_paged_swa_ring_d128 C=%d m=%d (direct ring, pos<=4096): PASS\n",
                    n_slots, m_per_slot);
    }
    std::printf("  gqa_swa2048_d128 (prefill + ring M=1 + staged M=8/16): PASS\n");
}

kernels::TreeSpec make_t2_branching_tree(int n) {
    kernels::TreeSpec ts{};
    ts.num_nodes = n;
    for (int i = 0; i < kernels::k_max_tree_nodes; ++i) ts.parent[i] = -1;
    ts.depth[0] = 0;
    ts.attn_mask[0] = 1ULL;
    auto link = [&](int child, int par) {
        ts.parent[child] = static_cast<int8_t>(par);
        ts.depth[child] = static_cast<int8_t>(ts.depth[par] + 1);
        ts.attn_mask[child] = ts.attn_mask[par] | (uint64_t{1} << child);
        ts.child_mask[par] |= (uint64_t{1} << child);
        if (ts.depth[child] > ts.max_depth) ts.max_depth = ts.depth[child];
    };
    if (n == 64) {
        for (int i = 1; i <= 30; ++i) link(i, (i % 6 == 1) ? 0 : (i - 1));
        link(31, 0);
        link(32, 31);
        for (int i = 33; i <= 46; ++i) link(i, (i % 5 == 0) ? 31 : (i - 1));
        link(47, 32);
        for (int i = 48; i <= 62; ++i) link(i, (i % 4 == 0) ? 32 : (i - 1));
        link(63, 47);
    } else {
        for (int i = 1; i < n; ++i) {
            const int par = (i % 4 == 1) ? 0 : (i - 1);
            link(i, par);
        }
    }
    return ts;
}

std::vector<double> cpu_gqa_ref_hd(const std::vector<float>& q, const std::vector<float>& k,
                                   const std::vector<float>& v, int q_heads, int kv_heads, int hd,
                                   int m, const std::vector<std::vector<int>>& keys_per_row) {
    const int gqa = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> out(static_cast<std::size_t>(m) * q_heads * hd, 0.0);
    for (int mi = 0; mi < m; ++mi) {
        const auto& keys = keys_per_row[static_cast<std::size_t>(mi)];
        for (int hq = 0; hq < q_heads; ++hq) {
            const int g = hq / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq) * hd;
            double mx = -1e300;
            std::vector<double> logits(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                const std::size_t k_off = (static_cast<std::size_t>(keys[j]) * kv_heads + g) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += static_cast<double>(q[q_off + d]) * k[k_off + d];
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            std::vector<double> probs(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                probs[j] = std::exp(logits[j] - mx);
                l += probs[j];
            }
            const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    acc += probs[j] * v[(static_cast<std::size_t>(keys[j]) * kv_heads + g) * hd + d];
                }
                out[q_off + d] = acc * inv_l;
            }
        }
    }
    return out;
}

void test_gqa_tree_64_and_linear_m64(GpuContext& gpu) {
    Rng rng(20261220ULL);

    auto run_tree_case = [&](kv::Format fmt, int hd, int pos0, int n_nodes, int window,
                             bool check_m1_bitexact) {
        const attn::GqaShape shp{.q_heads = (hd == 128) ? 32 : 16, .kv_heads = 2, .head_dim = hd};
        const kernels::TreeSpec ts = make_t2_branching_tree(n_nodes);
        const int total_toks = pos0 + n_nodes;
        const std::size_t kv_tok = static_cast<std::size_t>(shp.kv_heads) * hd;
        const std::size_t q_tok = static_cast<std::size_t>(shp.q_heads) * hd;

        const auto h_k = randn_bf16(rng, static_cast<std::size_t>(total_toks) * kv_tok, 0.35);
        const auto h_v = randn_bf16(rng, static_cast<std::size_t>(total_toks) * kv_tok, 0.35);
        const auto h_q = randn_bf16(rng, static_cast<std::size_t>(n_nodes) * q_tok, 0.35);
        const auto h_k_bf = to_bf16(h_k);
        const auto h_v_bf = to_bf16(h_v);
        const auto h_q_bf = to_bf16(h_q);

        DeviceArray<uint16_t> d_q(h_q_bf), d_k_in(h_k_bf), d_v_in(h_v_bf);
        DeviceArray<uint64_t> d_mask(std::vector<uint64_t>(ts.attn_mask, ts.attn_mask + n_nodes));
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
        const std::size_t sc_b = attn::gqa_decode_scratch_bytes(n_nodes, shp);
        DeviceArray<uint8_t> d_sc(sc_b);
        d_sc.poison(0xFF, gpu.stream.get());
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(n_nodes) * q_tok);

        const bool is_ring_overlay = (fmt == kv::Format::bf16 && window > 0);
        const int cache_cap = is_ring_overlay ? window : std::max(total_toks, 16);
        DeviceArray<uint8_t> d_kc(std::max<std::size_t>(16u, attn::gqa_k_bytes(fmt, cache_cap, shp.kv_heads, hd)));
        DeviceArray<uint8_t> d_vc(std::max<std::size_t>(16u, attn::gqa_v_bytes(fmt, cache_cap, shp.kv_heads, hd)));
        DeviceArray<uint8_t> d_ac(std::max<std::size_t>(16u, attn::gqa_aux_bytes(fmt, cache_cap, shp.kv_heads, hd)));
        DeviceArray<uint16_t> d_ks(std::max<std::size_t>(16u, attn::gqa_seal_sink_bytes(shp.kv_heads, hd) / 2));
        DeviceArray<uint16_t> d_vs(std::max<std::size_t>(16u, attn::gqa_seal_sink_bytes(shp.kv_heads, hd) / 2));
        DeviceArray<uint16_t> d_kw(std::max<std::size_t>(
            16u, is_ring_overlay ? (static_cast<std::size_t>(n_nodes) * kv_tok)
                                 : (attn::gqa_seal_win_bytes(shp.kv_heads, hd) / 2)));
        DeviceArray<uint16_t> d_vw(std::max<std::size_t>(
            16u, is_ring_overlay ? (static_cast<std::size_t>(n_nodes) * kv_tok)
                                 : (attn::gqa_seal_win_bytes(shp.kv_heads, hd) / 2)));

        if (is_ring_overlay) {
            std::vector<uint16_t> rk(static_cast<std::size_t>(window) * kv_tok, 0u);
            std::vector<uint16_t> rv(static_cast<std::size_t>(window) * kv_tok, 0u);
            const int k_start = std::max(0, pos0 - window);
            for (int t = k_start; t < pos0; ++t) {
                const int rs = t % window;
                std::copy_n(h_k_bf.data() + static_cast<std::size_t>(t) * kv_tok, kv_tok,
                            rk.data() + static_cast<std::size_t>(rs) * kv_tok);
                std::copy_n(h_v_bf.data() + static_cast<std::size_t>(t) * kv_tok, kv_tok,
                            rv.data() + static_cast<std::size_t>(rs) * kv_tok);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_kc.get(), rk.data(), rk.size() * 2, cudaMemcpyHostToDevice,
                                       gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vc.get(), rv.data(), rv.size() * 2, cudaMemcpyHostToDevice,
                                       gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_kw.get(), h_k_bf.data() + static_cast<std::size_t>(pos0) * kv_tok,
                                       static_cast<std::size_t>(n_nodes) * kv_tok * 2,
                                       cudaMemcpyHostToDevice, gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vw.get(), h_v_bf.data() + static_cast<std::size_t>(pos0) * kv_tok,
                                       static_cast<std::size_t>(n_nodes) * kv_tok * 2,
                                       cudaMemcpyHostToDevice, gpu.stream.get()));
        } else {
            attn::gqa_pack_kv({.format = fmt,
                               .k = d_k_in.get(),
                               .v = d_v_in.get(),
                               .tokens = total_toks,
                               .pos0 = 0,
                               .k_cache = d_kc.get(),
                               .v_cache = d_vc.get(),
                               .aux_cache = d_ac.get(),
                               .k_sink = d_ks.get(),
                               .v_sink = d_vs.get(),
                               .k_win = d_kw.get(),
                               .v_win = d_vw.get(),
                               .shape = shp},
                              gpu.stream.get());
        }

        attn::GqaDecode dec{};
        dec.q = d_q.get();
        dec.format = fmt;
        dec.k_cache = d_kc.get();
        dec.v_cache = d_vc.get();
        dec.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
        dec.k_sink = kv::is_sealed(fmt) ? d_ks.get() : nullptr;
        dec.v_sink = kv::is_sealed(fmt) ? d_vs.get() : nullptr;
        dec.k_win = (kv::is_sealed(fmt) || is_ring_overlay) ? d_kw.get() : nullptr;
        dec.v_win = (kv::is_sealed(fmt) || is_ring_overlay) ? d_vw.get() : nullptr;
        dec.m = n_nodes;
        dec.pos0 = pos0;
        dec.pos_dev = d_pos.get();
        dec.max_ctx_tokens = total_toks;
        dec.tree_attn_mask = d_mask.get();
        dec.window = window;
        dec.scratch = d_sc.get();
        dec.scratch_bytes = sc_b;
        dec.out = d_out.get();
        dec.shape = shp;
        dec.sms = gpu.facts.sms;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        const auto got_u16 = d_out.download();
        const auto got_f32 = bf16_download(d_out);

        std::vector<std::vector<int>> keys_per_row(static_cast<std::size_t>(n_nodes));
        for (int mi = 0; mi < n_nodes; ++mi) {
            std::vector<int> anc;
            for (int j = 0; j < n_nodes; ++j) {
                if (((ts.attn_mask[mi] >> j) & 1ULL) != 0ULL) anc.push_back(j);
            }
            const int ctx_len = pos0 + static_cast<int>(anc.size());
            const int k_lo = (window > 0 && ctx_len > window) ? (ctx_len - window) : 0;
            for (int t = k_lo; t < pos0; ++t) keys_per_row[static_cast<std::size_t>(mi)].push_back(t);
            for (int a : anc) keys_per_row[static_cast<std::size_t>(mi)].push_back(pos0 + a);
        }
        const auto ref = cpu_gqa_ref_hd(h_q, h_k, h_v, shp.q_heads, shp.kv_heads, hd, n_nodes, keys_per_row);
        for (float v : got_f32) SEPPIA_TEST_CHECK(std::isfinite(v));
        const double r = rel_l2(got_f32, ref);
        const double cs = cosine(got_f32, ref);
        if (fmt == kv::Format::fp8) {
            SEPPIA_TEST_CHECK(r < 0.035 && cs > 0.999);
        } else {
            check_gqa_accuracy(fmt, r, cs);
        }

        if (check_m1_bitexact) {
            std::vector<int> probe_nodes = {0, n_nodes - 1};
            if (n_nodes >= 33) {
                probe_nodes.push_back(31);
                probe_nodes.push_back(32);
            }
            if (n_nodes == 64) probe_nodes.push_back(47);
            for (int mi : probe_nodes) {
                std::vector<int> anc;
                for (int j = 0; j < n_nodes; ++j) {
                    if (((ts.attn_mask[mi] >> j) & 1ULL) != 0ULL) anc.push_back(j);
                }
                const int m1_ctx = pos0 + static_cast<int>(anc.size());
                std::vector<uint16_t> k1(static_cast<std::size_t>(m1_ctx) * kv_tok);
                std::vector<uint16_t> v1(static_cast<std::size_t>(m1_ctx) * kv_tok);
                std::copy_n(h_k_bf.data(), static_cast<std::size_t>(pos0) * kv_tok, k1.data());
                std::copy_n(h_v_bf.data(), static_cast<std::size_t>(pos0) * kv_tok, v1.data());
                for (std::size_t d = 0; d < anc.size(); ++d) {
                    std::copy_n(h_k_bf.data() + static_cast<std::size_t>(pos0 + anc[d]) * kv_tok,
                                kv_tok, k1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok);
                    std::copy_n(h_v_bf.data() + static_cast<std::size_t>(pos0 + anc[d]) * kv_tok,
                                kv_tok, v1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok);
                }
                DeviceArray<uint16_t> dq1(std::vector<uint16_t>(
                    h_q_bf.begin() + static_cast<std::ptrdiff_t>(mi * q_tok),
                    h_q_bf.begin() + static_cast<std::ptrdiff_t>((mi + 1) * q_tok)));
                DeviceArray<uint16_t> dk1(k1), dv1(v1), do1(q_tok);
                DeviceArray<int64_t> dp1(std::vector<int64_t>{m1_ctx - 1});
                const std::size_t sc1_b = attn::gqa_decode_scratch_bytes(1, shp);
                DeviceArray<uint8_t> dsc1(sc1_b);
                dsc1.poison(0xFF, gpu.stream.get());

                const int c1_cap = is_ring_overlay ? window : std::max(m1_ctx, 16);
                DeviceArray<uint8_t> c1k(std::max<std::size_t>(16u, attn::gqa_k_bytes(fmt, c1_cap, shp.kv_heads, hd)));
                DeviceArray<uint8_t> c1v(std::max<std::size_t>(16u, attn::gqa_v_bytes(fmt, c1_cap, shp.kv_heads, hd)));
                DeviceArray<uint8_t> c1a(std::max<std::size_t>(16u, attn::gqa_aux_bytes(fmt, c1_cap, shp.kv_heads, hd)));
                DeviceArray<uint16_t> s1k(std::max<std::size_t>(16u, attn::gqa_seal_sink_bytes(shp.kv_heads, hd) / 2));
                DeviceArray<uint16_t> s1v(std::max<std::size_t>(16u, attn::gqa_seal_sink_bytes(shp.kv_heads, hd) / 2));
                DeviceArray<uint16_t> w1k(std::max<std::size_t>(16u, attn::gqa_seal_win_bytes(shp.kv_heads, hd) / 2));
                DeviceArray<uint16_t> w1v(std::max<std::size_t>(16u, attn::gqa_seal_win_bytes(shp.kv_heads, hd) / 2));

                if (is_ring_overlay) {
                    std::vector<uint16_t> rk(static_cast<std::size_t>(window) * kv_tok, 0u);
                    std::vector<uint16_t> rv(static_cast<std::size_t>(window) * kv_tok, 0u);
                    const int k_start = std::max(0, m1_ctx - window);
                    for (int t = k_start; t < m1_ctx; ++t) {
                        const int rs = t % window;
                        std::copy_n(k1.data() + static_cast<std::size_t>(t) * kv_tok, kv_tok,
                                    rk.data() + static_cast<std::size_t>(rs) * kv_tok);
                        std::copy_n(v1.data() + static_cast<std::size_t>(t) * kv_tok, kv_tok,
                                    rv.data() + static_cast<std::size_t>(rs) * kv_tok);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(c1k.get(), rk.data(), rk.size() * 2,
                                               cudaMemcpyHostToDevice, gpu.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(c1v.get(), rv.data(), rv.size() * 2,
                                               cudaMemcpyHostToDevice, gpu.stream.get()));
                } else {
                    attn::gqa_pack_kv({.format = fmt,
                                       .k = dk1.get(),
                                       .v = dv1.get(),
                                       .tokens = m1_ctx,
                                       .pos0 = 0,
                                       .k_cache = c1k.get(),
                                       .v_cache = c1v.get(),
                                       .aux_cache = c1a.get(),
                                       .k_sink = s1k.get(),
                                       .v_sink = s1v.get(),
                                       .k_win = w1k.get(),
                                       .v_win = w1v.get(),
                                       .shape = shp},
                                      gpu.stream.get());
                }

                DeviceArray<uint16_t> d_out_s1(static_cast<std::size_t>(n_nodes) * q_tok);
                attn::GqaDecode dec_s1 = dec;
                dec_s1.scratch = nullptr;
                dec_s1.scratch_bytes = 0;
                dec_s1.out = d_out_s1.get();
                attn::gqa_decode(dec_s1, gpu.stream.get());
                gpu.sync();
                const auto got_s1_u16 = d_out_s1.download();

                attn::GqaDecode d1{};
                d1.q = dq1.get();
                d1.format = fmt;
                d1.k_cache = c1k.get();
                d1.v_cache = c1v.get();
                d1.aux_cache = (fmt == kv::Format::bf16) ? nullptr : c1a.get();
                d1.k_sink = kv::is_sealed(fmt) ? s1k.get() : nullptr;
                d1.v_sink = kv::is_sealed(fmt) ? s1v.get() : nullptr;
                d1.k_win = kv::is_sealed(fmt) ? w1k.get() : nullptr;
                d1.v_win = kv::is_sealed(fmt) ? w1v.get() : nullptr;
                d1.m = 1;
                d1.pos0 = m1_ctx - 1;
                d1.pos_dev = dp1.get();
                d1.max_ctx_tokens = m1_ctx;
                d1.window = window;
                d1.scratch = nullptr;
                d1.scratch_bytes = 0;
                d1.out = do1.get();
                d1.shape = shp;
                d1.sms = gpu.facts.sms;
                attn::gqa_decode(d1, gpu.stream.get());
                gpu.sync();

                const auto ref1 = do1.download();
                const int cmp = std::memcmp(got_s1_u16.data() + static_cast<std::size_t>(mi) * q_tok,
                                            ref1.data(), q_tok * sizeof(uint16_t));
                SEPPIA_TEST_EQ(cmp, 0);
            }
        }
    };

    for (int n : {1, 3, 4, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64}) {
        run_tree_case(kv::Format::bf16, 256, 13, n, 0, true);
    }
    for (int p0 : {0, 4, 10, 15, 16, 17, 255}) {
        run_tree_case(kv::Format::bf16, 256, p0, 32, 0, true);
    }
    for (int hd : {128, 256}) {
        for (kv::Format fmt :
             {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4}) {
            run_tree_case(fmt, hd, 320, 64, 0, !kv::is_sealed(fmt));
        }
        run_tree_case(kv::Format::seal4, hd, 319, 16, 0, true);
        run_tree_case(kv::Format::seal4, hd, 180, 64, 0, true);
    }
    run_tree_case(kv::Format::bf16, 128, 60, 32, 64, true);
    run_tree_case(kv::Format::bf16, 256, 124, 64, 128, true);

    for (int hd : {128, 256}) {
        const attn::GqaShape shp{.q_heads = (hd == 128) ? 32 : 16, .kv_heads = 2, .head_dim = hd};
        constexpr int k_pos0 = 4096;
        constexpr int k_max_m = 64;
        const std::size_t kv_tok = static_cast<std::size_t>(shp.kv_heads) * hd;
        const std::size_t q_tok = static_cast<std::size_t>(shp.q_heads) * hd;
        const auto hk = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_max_m) * kv_tok, 0.35);
        const auto hv = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_max_m) * kv_tok, 0.35);
        const auto hq = randn_bf16(rng, static_cast<std::size_t>(k_max_m) * q_tok, 0.35);
        DeviceArray<uint16_t> dk(to_bf16(hk)), dv(to_bf16(hv)), dq(to_bf16(hq));
        for (int m : {16, 32, 64}) {
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shp);
            DeviceArray<uint8_t> dsc(sc_b);
            dsc.poison(0xFF, gpu.stream.get());
            DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * q_tok);
            attn::GqaDecode d{};
            d.q = dq.get();
            d.format = kv::Format::bf16;
            d.k_cache = dk.get();
            d.v_cache = dv.get();
            d.m = m;
            d.pos0 = k_pos0;
            d.max_ctx_tokens = k_pos0 + m;
            d.scratch = dsc.get();
            d.scratch_bytes = sc_b;
            d.out = dout.get();
            d.shape = shp;
            d.sms = gpu.facts.sms;
            attn::gqa_decode(d, gpu.stream.get());
            gpu.sync();
            const auto got = bf16_download(dout);
            std::vector<std::vector<int>> keys(static_cast<std::size_t>(m));
            for (int mi = 0; mi < m; ++mi) {
                keys[static_cast<std::size_t>(mi)].resize(static_cast<std::size_t>(k_pos0 + mi + 1));
                std::iota(keys[static_cast<std::size_t>(mi)].begin(),
                          keys[static_cast<std::size_t>(mi)].end(), 0);
            }
            const auto ref = cpu_gqa_ref_hd(hq, hk, hv, shp.q_heads, shp.kv_heads, hd, m, keys);
            check_gqa_accuracy(kv::Format::bf16, rel_l2(got, ref), cosine(got, ref));
        }
    }
    std::printf("  gqa_tree_64_and_linear_m64 (N=1..64, 4 fmts, HD=128/256, SWA, dense_m): PASS\n");
}

void test_qsa_wave_r6a_dispatch_and_slots(const GpuContext& gpu, bool fast) {
    Rng rng(20261221ULL);

    {
        constexpr int k_m = 64;
        constexpr int k_r = 4;
        constexpr int k_n_blocks = 128;
        constexpr int k_budget = 64;
        constexpr int k_top = k_budget / k_r;
        const int64_t pos0 = 256;
        const auto q_h = to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.5));
        std::vector<uint8_t> pool(static_cast<std::size_t>(k_n_blocks) * k_qsa_d, 0u);
        for (int b = 0; b < k_n_blocks; ++b) {
            for (int d = 0; d < k_qsa_d; ++d) {
                const float v = (b >= pos0 / k_r) ? 448.0f : static_cast<float>(rng.normal() * 0.5);
                pool[static_cast<std::size_t>(b) * k_qsa_d + d] = f32_to_e4m3(v);
            }
        }
        DeviceArray<uint16_t> d_q(q_h);
        DeviceArray<uint8_t> d_pool(pool);
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_n_blocks);
        DeviceArray<uint8_t> d_ws(ws_b);
        d_ws.poison(0xEF, gpu.stream.get());
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_top), d_cnt(k_m);
        attn::QsaIndexSelect sel = make_qsa_select(d_q.get(), d_pool.get(), k_m, k_r, k_budget, pos0,
                                                   nullptr, k_n_blocks, d_ws.get(), ws_b,
                                                   d_sel.get(), d_cnt.get(), true);
        sel.tree_mode = true;
        attn::qsa_index_select(sel, gpu.stream.get());
        gpu.sync();
        const auto got_sel = d_sel.download(), got_cnt = d_cnt.download();
        const int vis_cap = static_cast<int>((pos0 + 1) / k_r);
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_cnt[r], k_top);
            for (int i = 0; i < k_top; ++i) {
                const int32_t b = got_sel[static_cast<std::size_t>(r) * k_top + i];
                SEPPIA_TEST_CHECK(b >= 0 && b < vis_cap);
            }
        }
        std::printf("  qsa_tree_mode_m64_poison_guard: PASS\n");
    }

    {
        constexpr int k_hq_w = 16;
        constexpr int k_nb = 20000;
        constexpr int k_top = 64;
        std::vector<uint8_t> pool(static_cast<std::size_t>(k_nb) * k_qsa_d);
        for (auto& b : pool) b = f32_to_e4m3(static_cast<float>(rng.normal() * 0.4));
        DeviceArray<uint8_t> d_pool(pool);
        const std::vector<int> ms = fast ? std::vector<int>{17, 64} : std::vector<int>{1, 8, 17, 32, 64};
        for (int m : ms) {
            const auto q_h = to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * k_hq_w * k_qsa_d, 0.5));
            const auto qw_h = to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * k_hq_w, 0.5));
            DeviceArray<uint16_t> d_q(q_h), d_qw(qw_h);
            const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, k_nb);
            DeviceArray<uint8_t> d_ws(ws_b);
            d_ws.poison(0xFF, gpu.stream.get());
            DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * k_top), d_cnt(m);
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = d_pool.get();
            sel.m = m;
            sel.q_heads = k_hq_w;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = 1;
            sel.budget_tokens = k_top;
            sel.pos0 = k_nb - m;
            sel.max_blocks = k_nb;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = ws_b;
            sel.selected_blocks = d_sel.get();
            sel.selected_counts = d_cnt.get();
            sel.sort_output = true;
            sel.q_weights_bf16 = d_qw.get();
            sel.score_scale = 1.0f;
            attn::qsa_index_select(sel, gpu.stream.get());

            DeviceArray<int32_t> d_sel1(k_top), d_cnt1(1);
            const int check_row = m - 1;
            attn::QsaIndexSelect s1 = sel;
            s1.q_idx = d_q.get() + static_cast<std::size_t>(check_row) * k_hq_w * k_qsa_d;
            s1.q_weights_bf16 = d_qw.get() + static_cast<std::size_t>(check_row) * k_hq_w;
            s1.m = 1;
            s1.pos0 = k_nb - m + check_row;
            s1.selected_blocks = d_sel1.get();
            s1.selected_counts = d_cnt1.get();
            attn::qsa_index_select(s1, gpu.stream.get());
            gpu.sync();
            const auto got = d_sel.download(), ref = d_sel1.download();
            for (int i = 0; i < k_top; ++i) {
                SEPPIA_TEST_EQ(got[static_cast<std::size_t>(check_row) * k_top + i], ref[i]);
            }
        }
        std::printf("  qsa_weighted_dsa_multi_cta_m17_to_64: PASS\n");
    }

    {
        constexpr int k_r = 4;
        constexpr int k_budget = 256;
        constexpr int k_top = k_budget / k_r;
        constexpr int k_draft = 7;
        constexpr int k_row_per_slot = k_draft + 1;
        constexpr int k_pages_per_slot = 5000;
        constexpr int k_max_blocks = (k_pages_per_slot * attn::k_kv_page_tokens) / k_r;
        static_assert(k_max_blocks == 20000);
        const std::vector<int> cs = fast ? std::vector<int>{2, 4} : std::vector<int>{2, 4, 8};
        for (int c : cs) {
            const int max_rows = c * k_row_per_slot;
            const int total_pages = c * k_pages_per_slot;
            const int blks_per_page = attn::k_kv_page_tokens / k_r;
            std::vector<uint8_t> pool(static_cast<std::size_t>(total_pages) * blks_per_page * k_qsa_d);
            uint64_t hst = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(c);
            for (uint8_t& byte : pool) {
                hst ^= hst >> 12;
                hst ^= hst << 25;
                hst ^= hst >> 27;
                byte = static_cast<uint8_t>((hst * 0x2545F4914F6CDD1DULL) >> 57) & 0x7Eu;
            }
            std::vector<int32_t> bt(static_cast<std::size_t>(total_pages));
            for (int p = 0; p < total_pages; ++p) bt[static_cast<std::size_t>(p)] = total_pages - 1 - p;
            std::vector<kernels::SlotInput> slots(static_cast<std::size_t>(c));
            for (int b = 0; b < c; ++b) {
                slots[static_cast<std::size_t>(b)] = kernels::SlotInput{
                    .slot_id = b,
                    .token_id = 1,
                    .seq_tokens = k_max_blocks * k_r - k_row_per_slot - b * 4,
                    .draft_tokens = k_draft,
                    .offset_rows = b * k_row_per_slot};
            }
            const auto q_h = to_bf16(randn_bf16(rng, static_cast<std::size_t>(max_rows) * k_qsa_hq * k_qsa_d, 0.5));
            DeviceArray<uint8_t> d_pool(pool);
            DeviceArray<int32_t> d_bt(bt);
            DeviceArray<kernels::SlotInput> d_slots(slots);
            DeviceArray<uint16_t> d_q(q_h);
            const std::size_t ws_b = attn::qsa_index_select_slots_scratch_bytes(max_rows, k_max_blocks);
            DeviceArray<uint8_t> d_ws(ws_b);
            d_ws.poison(0xFF, gpu.stream.get());
            DeviceArray<int32_t> d_sel(static_cast<std::size_t>(max_rows) * k_top), d_cnt(max_rows);

            attn::QsaIndexSelectSlots sl{};
            sl.q_idx = d_q.get();
            sl.k_pool_fp8 = d_pool.get();
            sl.block_tables = d_bt.get();
            sl.max_pages_per_slot = k_pages_per_slot;
            sl.slots_dev = d_slots.get();
            sl.bucket_slots = c;
            sl.max_rows = max_rows;
            sl.q_heads = k_qsa_hq;
            sl.head_dim = k_qsa_d;
            sl.compress_ratio = k_r;
            sl.budget_tokens = k_budget;
            sl.max_blocks = k_max_blocks;
            sl.scratch = d_ws.get();
            sl.scratch_bytes = ws_b;
            sl.selected_blocks = d_sel.get();
            sl.selected_counts = d_cnt.get();
            sl.sort_output = true;
            attn::qsa_index_select_slots(sl, gpu.stream.get());

            const int b_chk = c - 1;
            const std::size_t ws1 = attn::qsa_index_select_scratch_bytes(k_row_per_slot, k_max_blocks);
            DeviceArray<uint8_t> d_ws1(ws1);
            DeviceArray<int32_t> d_sel1(static_cast<std::size_t>(k_row_per_slot) * k_top),
                d_cnt1(k_row_per_slot);
            attn::QsaIndexSelect s1 = make_qsa_select(
                d_q.get() + static_cast<std::size_t>(b_chk * k_row_per_slot) * k_qsa_hq * k_qsa_d,
                d_pool.get(), k_row_per_slot, k_r, k_budget,
                slots[static_cast<std::size_t>(b_chk)].seq_tokens, nullptr, k_max_blocks,
                d_ws1.get(), ws1, d_sel1.get(), d_cnt1.get(), true);
            s1.block_table = d_bt.get() + b_chk * k_pages_per_slot;
            s1.max_pages = k_pages_per_slot;
            attn::qsa_index_select(s1, gpu.stream.get());
            gpu.sync();

            const auto got = d_sel.download(), ref = d_sel1.download();
            const auto gc = d_cnt.download(), rc = d_cnt1.download();
            for (int r = 0; r < k_row_per_slot; ++r) {
                SEPPIA_TEST_EQ(gc[b_chk * k_row_per_slot + r], rc[r]);
                for (int i = 0; i < k_top; ++i) {
                    SEPPIA_TEST_EQ(
                        got[static_cast<std::size_t>(b_chk * k_row_per_slot + r) * k_top + i],
                        ref[static_cast<std::size_t>(r) * k_top + i]);
                }
            }
        }
        std::printf("  qsa_index_select_slots_tc_and_multi_cta (C=2..8, blocks=20000): PASS\n");
    }

    {
        Rng branch_rng(0xB17E5A12ULL);
        constexpr int k_r = 16;
        constexpr int k_top = 128;
        constexpr int k_budget = k_top * k_r;
        constexpr int k_pos0 = 3917;
        constexpr int k_max_blocks = 260;
        constexpr int k_m = 6;
        const std::vector<int8_t> h_depth{0, 1, 2, 3, 4, 19};
        const std::vector<int> expected_k{128, 128, 127, 127, 127, 126};
        kernels::TreeSpec branch_ts = kernels::make_linear_tree_spec(k_m);
        for (int r = 0; r < k_m; ++r) branch_ts.depth[r] = h_depth[static_cast<std::size_t>(r)];
        branch_ts.max_depth = 19;
        std::vector<uint8_t> pool(static_cast<std::size_t>(k_max_blocks) * k_qsa_d);
        uint64_t hst = 0xB17E5A12D192ED03ULL;
        for (uint8_t& byte : pool) {
            hst ^= hst >> 12;
            hst ^= hst << 25;
            hst ^= hst >> 27;
            byte = static_cast<uint8_t>((hst * 0x2545F4914F6CDD1DULL) >> 57) & 0x7Eu;
        }
        const auto q_h = to_bf16(
            randn_bf16(branch_rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.5));

        DeviceArray<uint8_t> d_pool(pool);
        DeviceArray<uint16_t> d_q(q_h);
        DeviceArray<kernels::TreeSpec> d_branch_ts(std::vector<kernels::TreeSpec>{branch_ts});
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_max_blocks);
        DeviceArray<uint8_t> d_ws(ws_b);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_top), d_cnt(k_m);

        attn::QsaIndexSelect sel = make_qsa_select(
            d_q.get(), d_pool.get(), k_m, k_r, k_budget, k_pos0, nullptr, k_max_blocks, d_ws.get(),
            ws_b, d_sel.get(), d_cnt.get(), false);
        sel.tree_mode = true;
        sel.tree_spec = d_branch_ts.get();
        attn::qsa_index_select(sel, gpu.stream.get());
        gpu.sync();

        const auto got = d_sel.download();
        const auto cnt = d_cnt.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(cnt[static_cast<std::size_t>(r)], expected_k[static_cast<std::size_t>(r)]);
            for (int i = 0; i < k_top; ++i) {
                const int32_t blk = got[static_cast<std::size_t>(r) * k_top + i];
                if (i < expected_k[static_cast<std::size_t>(r)]) {
                    SEPPIA_TEST_CHECK(blk >= 0 && blk < (k_pos0 / k_r));
                } else {
                    SEPPIA_TEST_EQ(blk, -1);
                }
            }
        }

        const kernels::TreeSpec lin_ts = kernels::make_linear_tree_spec(k_m);
        DeviceArray<kernels::TreeSpec> d_lin_ts(std::vector<kernels::TreeSpec>{lin_ts});
        DeviceArray<int32_t> d_lin_sel(static_cast<std::size_t>(k_m) * k_top), d_lin_cnt(k_m);
        DeviceArray<int32_t> d_ref_sel(static_cast<std::size_t>(k_m) * k_top), d_ref_cnt(k_m);
        attn::QsaIndexSelect lin_sel = sel;
        lin_sel.selected_blocks = d_lin_sel.get();
        lin_sel.selected_counts = d_lin_cnt.get();
        lin_sel.tree_spec = d_lin_ts.get();
        attn::qsa_index_select(lin_sel, gpu.stream.get());
        attn::QsaIndexSelect ref_sel = sel;
        ref_sel.selected_blocks = d_ref_sel.get();
        ref_sel.selected_counts = d_ref_cnt.get();
        ref_sel.tree_mode = false;
        ref_sel.tree_spec = nullptr;
        attn::qsa_index_select(ref_sel, gpu.stream.get());
        gpu.sync();
        SEPPIA_TEST_EQ(d_lin_cnt.download(), d_ref_cnt.download());
        SEPPIA_TEST_EQ(d_lin_sel.download(), d_ref_sel.download());

        std::vector<int32_t> bt(k_max_blocks);
        for (int p = 0; p < k_max_blocks; ++p) bt[static_cast<std::size_t>(p)] = p;
        kernels::SlotInput slot{};
        slot.slot_id = 0;
        slot.seq_tokens = k_pos0;
        slot.offset_rows = 0;
        slot.draft_tokens = k_m - 1;
        kernels::TreeSpec ts = kernels::make_linear_tree_spec(k_m);
        for (int r = 0; r < k_m; ++r) ts.depth[r] = h_depth[static_cast<std::size_t>(r)];
        DeviceArray<int32_t> d_bt(bt);
        DeviceArray<kernels::SlotInput> d_slots(std::vector<kernels::SlotInput>{slot});
        DeviceArray<kernels::TreeSpec> d_trees(std::vector<kernels::TreeSpec>{ts});
        const std::size_t sl_ws_b = attn::qsa_index_select_slots_scratch_bytes(k_m, k_max_blocks);
        DeviceArray<uint8_t> d_sl_ws(sl_ws_b);
        DeviceArray<int32_t> d_sl_sel(static_cast<std::size_t>(k_m) * k_top), d_sl_cnt(k_m);

        attn::QsaIndexSelectSlots sl{};
        sl.q_idx = d_q.get();
        sl.k_pool_fp8 = d_pool.get();
        sl.block_tables = d_bt.get();
        sl.max_pages_per_slot = k_max_blocks;
        sl.slots_dev = d_slots.get();
        sl.bucket_slots = 1;
        sl.max_rows = k_m;
        sl.q_heads = k_qsa_hq;
        sl.head_dim = k_qsa_d;
        sl.compress_ratio = k_r;
        sl.budget_tokens = k_budget;
        sl.max_blocks = k_max_blocks;
        sl.read_only_verify = true;
        sl.scratch = d_sl_ws.get();
        sl.scratch_bytes = sl_ws_b;
        sl.selected_blocks = d_sl_sel.get();
        sl.selected_counts = d_sl_cnt.get();
        sl.sort_output = false;
        sl.slot_trees = d_trees.get();
        attn::qsa_index_select_slots(sl, gpu.stream.get());
        gpu.sync();

        const auto sl_got = d_sl_sel.download();
        const auto sl_cnt = d_sl_cnt.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(sl_cnt[static_cast<std::size_t>(r)],
                           expected_k[static_cast<std::size_t>(r)]);
            for (int i = 0; i < k_top; ++i) {
                SEPPIA_TEST_EQ(sl_got[static_cast<std::size_t>(r) * k_top + i],
                               got[static_cast<std::size_t>(r) * k_top + i]);
            }
        }
        std::printf("  qsa_tree_boundary_eff_top_blocks (solo+slots): PASS\n");
    }
}

void test_qsa_select_dynamic_aux(const GpuContext& gpu) {
    {
        Rng rng(0xC33A160ULL);
        constexpr int k_m = 160;
        constexpr int k_max_blocks = 20000;
        constexpr int k_r = 4;
        constexpr int k_top = 64;
        constexpr int k_budget = k_top * k_r;
        constexpr int k_phys_blocks = 512;
        constexpr int k_bpp = attn::k_kv_page_tokens / k_r;
        constexpr int k_phys_pages = k_phys_blocks / k_bpp;
        constexpr int k_logical_pages = (k_max_blocks + k_bpp - 1) / k_bpp;

        std::vector<int32_t> h_bt(static_cast<std::size_t>(k_logical_pages));
        for (int p = 0; p < k_logical_pages; ++p) {
            h_bt[static_cast<std::size_t>(p)] = p % k_phys_pages;
        }
        DeviceArray<int32_t> d_bt(h_bt);

        std::vector<uint8_t> h_pool(static_cast<std::size_t>(k_phys_blocks) * k_qsa_d);
        for (auto& b : h_pool) b = f32_to_e4m3(static_cast<float>(rng.normal() * 0.5));
        DeviceArray<uint8_t> d_pool(h_pool);

        const auto q_f = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.4);
        DeviceArray<uint16_t> d_q(to_bf16(q_f));

        const std::size_t score_b =
            static_cast<std::size_t>(k_m) * static_cast<std::size_t>(k_max_blocks) * sizeof(float);
        const std::size_t full_ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_max_blocks);
        SEPPIA_TEST_CHECK(full_ws_b > score_b);
        DeviceArray<uint8_t> d_ws(full_ws_b);
        DeviceArray<int32_t> d_sel_par(static_cast<std::size_t>(k_m) * k_top), d_cnt_par(k_m);
        DeviceArray<int32_t> d_sel_ref(static_cast<std::size_t>(k_m) * k_top), d_cnt_ref(k_m);

        const int64_t pos0 = static_cast<int64_t>(k_max_blocks) * k_r - k_m;
        attn::QsaIndexSelect sp = make_qsa_select(d_q.get(), d_pool.get(), k_m, k_r, k_budget, pos0,
                                                  nullptr, k_max_blocks, d_ws.get(), full_ws_b,
                                                  d_sel_par.get(), d_cnt_par.get(), true);
        sp.block_table = d_bt.get();
        sp.max_pages = k_logical_pages;
        attn::qsa_index_select(sp, gpu.stream.get());

        attn::QsaIndexSelect sr = sp;
        sr.scratch_bytes = score_b;
        sr.selected_blocks = d_sel_ref.get();
        sr.selected_counts = d_cnt_ref.get();
        attn::qsa_index_select(sr, gpu.stream.get());
        gpu.sync();

        SEPPIA_TEST_CHECK(d_cnt_par.download() == d_cnt_ref.download());
        SEPPIA_TEST_CHECK(d_sel_par.download() == d_sel_ref.download());
        std::printf("  qsa_select_dynamic_aux (m=%d blocks=%d): PASS\n",
                    k_m, k_max_blocks);
    }
}

void test_gqa_prefill_sparse_long_ctx_300k_1m_i8_fp8(const GpuContext& gpu) {
    VramScope vram;
    {
        Rng rng(0x5761000ULL);
        constexpr int k_phys_pages = 256;
        constexpr int k_phys_tokens = k_phys_pages * attn::k_kv_page_tokens;
        constexpr int k_cr = 4;
        constexpr int k_top = 64;
        constexpr int k_budget = k_top * k_cr;
        constexpr int k_tokens = 16;

        const auto kh = randn_bf16(rng, static_cast<std::size_t>(k_phys_tokens) * k_hkv * k_d, 0.35);
        const auto vh = randn_bf16(rng, static_cast<std::size_t>(k_phys_tokens) * k_hkv * k_d, 0.35);
        const auto qh = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_hq * k_d, 0.35);
        DeviceArray<uint16_t> d_k_in(to_bf16(kh)), d_v_in(to_bf16(vh)), d_q(to_bf16(qh));

        for (const int kv_len : {300032, 1048576}) {
            const int pos0 = kv_len - k_tokens;
            const int max_pages = kv_len / attn::k_kv_page_tokens;
            const int n_pool_blocks = pos0 / k_cr;
            std::vector<int32_t> h_bt(static_cast<std::size_t>(max_pages));
            for (int p = 0; p < max_pages; ++p) {
                h_bt[static_cast<std::size_t>(p)] = p % k_phys_pages;
            }
            DeviceArray<int32_t> d_bt(h_bt);

            std::vector<int32_t> h_sel(static_cast<std::size_t>(k_tokens) * k_top);
            const int stride = std::max(1, n_pool_blocks / (k_top + 8));
            for (int qi = 0; qi < k_tokens; ++qi) {
                const int base = (qi * 13) % stride;
                for (int b = 0; b < k_top; ++b) {
                    const int blk = std::min(n_pool_blocks - 1, base + b * stride);
                    h_sel[static_cast<std::size_t>(qi) * k_top + b] = blk;
                }
            }
            DeviceArray<int32_t> d_sel(h_sel);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(pos0)});

            for (const kv::Format fmt : {kv::Format::int8, kv::Format::fp8}) {
                PackedKv pkv(fmt, k_phys_tokens);
                pkv.pack(gpu, fmt, d_k_in.get(), d_v_in.get(), k_phys_tokens, 0);

                DeviceArray<uint16_t> d_out_tc(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
                DeviceArray<uint16_t> d_out_ref(d_out_tc.count());

                attn::GqaPrefill pf{};
                pf.q = d_q.get();
                pf.format = fmt;
                pkv.bind(pf);
                pf.tokens = k_tokens;
                pf.pos0 = pos0;
                pf.kv_len = kv_len;
                pf.selected_blocks = d_sel.get();
                pf.top_blocks = k_top;
                pf.compress_ratio = k_cr;
                pf.budget_tokens = k_budget;
                pf.out = d_out_tc.get();
                pf.shape = k_shape;
                pf.block_table = d_bt.get();
                pf.max_pages = max_pages;

                {
                    perf::RequestScope scope;
                    attn::gqa_prefill(pf, gpu.stream.get());
                    gpu.sync();
                    int fb_hits = 0;
                    for (int i = 0; i < scope.note_count; ++i) {
                        if (scope.notes[static_cast<std::size_t>(i)].tag == "gqa_i8tc_fallback") {
                            ++fb_hits;
                        }
                    }
                    SEPPIA_TEST_EQ(fb_hits, 0);
                }

                attn::GqaPrefill ref_pf = pf;
                ref_pf.pos0 = 0;
                ref_pf.pos_dev = d_pos.get();
                ref_pf.out = d_out_ref.get();
                attn::gqa_prefill(ref_pf, gpu.stream.get());
                gpu.sync();

                const auto got = bf16_download(d_out_tc);
                const auto ref = bf16_download(d_out_ref);
                const double rl2 = rel_l2(got, to_f64(ref));
                const double cos = cosine(got, to_f64(ref));
                const double max_rel = (fmt == kv::Format::fp8) ? 0.035 : 0.015;
                std::printf("  gqa_prefill_sparse_long_ctx %s kv_len=%d rel_l2=%.5f cos=%.6f\n",
                            std::string(kv::name_of(fmt)).c_str(), kv_len, rl2, cos);
                SEPPIA_TEST_CHECK(rl2 < max_rel && cos > 0.999);
            }
        }
    }
    vram.check_clean("gqa_prefill_sparse_long_ctx_300k_1m_i8_fp8");
}

void test_gqa_prefill_sparse_bitmap_vs_hash_exact_parity(const GpuContext& gpu) {
    VramScope vram;
    {
        Rng rng(0xB17A5400ULL);
        constexpr int k_phys_pages = 256;
        constexpr int k_phys_tokens = k_phys_pages * attn::k_kv_page_tokens;
        constexpr int k_cr = 4;
        constexpr int k_tokens = 16;
        constexpr int k_kv_bm = 32768;
        constexpr int k_kv_hash = 303104;
        static_assert(k_kv_bm % k_phys_tokens == 0);
        static_assert(131072 % k_phys_tokens == 0);
        static_assert(262144 % k_phys_tokens == 0);
        static_assert(k_kv_hash % k_phys_tokens == 0);

        const auto kh = randn_bf16(rng, static_cast<std::size_t>(k_phys_tokens) * k_hkv * k_d, 0.35);
        const auto vh = randn_bf16(rng, static_cast<std::size_t>(k_phys_tokens) * k_hkv * k_d, 0.35);
        const auto qh = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_hq * k_d, 0.35);
        DeviceArray<uint16_t> d_k_in(to_bf16(kh)), d_v_in(to_bf16(vh)), d_q(to_bf16(qh));

        const int max_pages_hash = k_kv_hash / attn::k_kv_page_tokens;
        std::vector<int32_t> h_bt(static_cast<std::size_t>(max_pages_hash));
        for (int p = 0; p < max_pages_hash; ++p) h_bt[static_cast<std::size_t>(p)] = p % k_phys_pages;
        DeviceArray<int32_t> d_bt(h_bt);

        struct Regime {
            const char* name;
            int top_blocks;
            int mode;
        };
        const std::array<Regime, 4> regimes{{
            {"small_u24", 8, 0},
            {"med_u160", 32, 1},
            {"hi_ovl_512", 512, 2},
            {"disjoint_4096", 512, 3},
        }};

        for (const kv::Format fmt : {kv::Format::int8, kv::Format::fp8, kv::Format::bf16}) {
            PackedKv pkv(fmt, k_phys_tokens);
            pkv.pack(gpu, fmt, d_k_in.get(), d_v_in.get(), k_phys_tokens, 0);
            const int kv_edge = (fmt == kv::Format::int8) ? 131072 : 262144;

            for (const Regime& reg : regimes) {
                const int top_b = reg.top_blocks;
                std::vector<int32_t> h_sel(static_cast<std::size_t>(k_tokens) * top_b, -1);
                for (int qi = 0; qi < k_tokens; ++qi) {
                    for (int b = 0; b < top_b; ++b) {
                        int blk = 0;
                        if (reg.mode == 0) {
                            blk = (qi & 7) * 3 + b * 2;
                        } else if (reg.mode == 1) {
                            blk = ((qi & 7) * 19 + b * 7) % 4000;
                        } else if (reg.mode == 2) {
                            blk = (b < 460) ? (b * 13 + 5) : (6000 + (qi & 7) * 60 + (b - 460));
                        } else {
                            blk = (qi & 7) * 512 + b;
                        }
                        h_sel[static_cast<std::size_t>(qi) * top_b + b] = blk;
                    }
                }
                DeviceArray<int32_t> d_sel(h_sel);

                auto run_at_kv = [&](int kv_len) -> std::vector<uint16_t> {
                    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
                    attn::GqaPrefill pf{};
                    pf.q = d_q.get();
                    pf.format = fmt;
                    pkv.bind(pf);
                    pf.tokens = k_tokens;
                    pf.pos0 = kv_len - k_tokens;
                    pf.kv_len = kv_len;
                    pf.selected_blocks = d_sel.get();
                    pf.top_blocks = top_b;
                    pf.compress_ratio = k_cr;
                    pf.budget_tokens = top_b * k_cr;
                    pf.out = d_out.get();
                    pf.shape = k_shape;
                    pf.block_table = d_bt.get();
                    pf.max_pages = kv_len / attn::k_kv_page_tokens;
                    perf::RequestScope scope;
                    attn::gqa_prefill(pf, gpu.stream.get());
                    gpu.sync();
                    for (int i = 0; i < scope.note_count; ++i) {
                        SEPPIA_TEST_CHECK(scope.notes[static_cast<std::size_t>(i)].tag !=
                                          "gqa_i8tc_fallback");
                    }
                    return d_out.download();
                };

                const auto out_bm = run_at_kv(k_kv_bm);
                const auto out_edge = run_at_kv(kv_edge);
                const auto out_hash = run_at_kv(k_kv_hash);
                SEPPIA_TEST_CHECK(std::memcmp(out_bm.data(), out_edge.data(),
                                              out_bm.size() * sizeof(uint16_t)) == 0);
                SEPPIA_TEST_CHECK(std::memcmp(out_bm.data(), out_hash.data(),
                                              out_bm.size() * sizeof(uint16_t)) == 0);
            }
            std::printf("  gqa_prefill_sparse_bitmap_vs_hash_exact %s (32K/%dK/303K): PASS (memcmp==0)\n",
                        std::string(kv::name_of(fmt)).c_str(), kv_edge / 1024);
        }
    }
    vram.check_clean("gqa_prefill_sparse_bitmap_vs_hash_exact_parity");
}

void test_gqa_and_qsa_u16_top_blocks_2048(const GpuContext& gpu) {
    VramScope vram;
    {
        Rng rng(0x2048C5ULL);
        constexpr int k_cr = 1;
        constexpr int k_top = 2048;
        constexpr int k_budget = k_top * k_cr;
        constexpr int k_kv_len = 4096;
        constexpr int k_u16_m = 64;
        constexpr int k_q_tokens = 16;

        {
            std::vector<uint8_t> h_pool(static_cast<std::size_t>(k_kv_len) * k_qsa_d);
            for (auto& b : h_pool) b = f32_to_e4m3(static_cast<float>(rng.normal() * 0.5));
            DeviceArray<uint8_t> d_pool(h_pool);
            const auto q_f =
                randn_bf16(rng, static_cast<std::size_t>(k_u16_m) * k_qsa_hq * k_qsa_d, 0.4);
            DeviceArray<uint16_t> d_q(to_bf16(q_f));

            const std::size_t u16_ws_b =
                static_cast<std::size_t>(k_u16_m) * attn::qsa_prefill_u16_row_bytes(k_kv_len);
            const std::size_t f32_ws_b =
                attn::qsa_index_select_scratch_bytes(k_u16_m, k_kv_len);
            DeviceArray<uint8_t> d_u16_ws(u16_ws_b);
            DeviceArray<uint8_t> d_f32_ws(f32_ws_b);
            DeviceArray<int32_t> d_sel_u16(static_cast<std::size_t>(k_u16_m) * k_top);
            DeviceArray<int32_t> d_sel_f32(static_cast<std::size_t>(k_u16_m) * k_top);
            DeviceArray<int32_t> d_cnt_u16(k_u16_m), d_cnt_f32(k_u16_m);

            const int64_t pos0 = k_kv_len - k_u16_m;
            attn::QsaIndexSelect su = make_qsa_select(
                d_q.get(), d_pool.get(), k_u16_m, k_cr, k_budget, pos0, nullptr, k_kv_len,
                d_u16_ws.get(), u16_ws_b, d_sel_u16.get(), d_cnt_u16.get(), false);
            attn::qsa_index_select(su, gpu.stream.get());

            attn::QsaIndexSelect sf = make_qsa_select(
                d_q.get(), d_pool.get(), k_u16_m, k_cr, k_budget, pos0, nullptr, k_kv_len,
                d_f32_ws.get(), f32_ws_b, d_sel_f32.get(), d_cnt_f32.get(), true);
            attn::qsa_index_select(sf, gpu.stream.get());
            gpu.sync();

            const auto hu = d_sel_u16.download();
            const auto hf = d_sel_f32.download();
            const auto cu = d_cnt_u16.download();
            const auto cf = d_cnt_f32.download();
            SEPPIA_TEST_CHECK(cu == cf);
            double recall_sum = 0.0;
            for (int r = 0; r < k_u16_m; ++r) {
                SEPPIA_TEST_EQ(cu[static_cast<std::size_t>(r)], k_top);
                std::vector<int32_t> ru(hu.begin() + static_cast<std::ptrdiff_t>(r) * k_top,
                                        hu.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_top);
                std::vector<int32_t> rf(hf.begin() + static_cast<std::ptrdiff_t>(r) * k_top,
                                        hf.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_top);
                for (int i = 1; i < k_top; ++i) SEPPIA_TEST_CHECK(ru[i] > ru[i - 1]);
                std::sort(rf.begin(), rf.end());
                int hits = 0;
                int iu = 0, if32 = 0;
                while (iu < k_top && if32 < k_top) {
                    if (ru[iu] == rf[if32]) { ++hits; ++iu; ++if32; }
                    else if (ru[iu] < rf[if32]) ++iu;
                    else ++if32;
                }
                recall_sum += static_cast<double>(hits) / static_cast<double>(k_top);
            }
            const double mean_recall = recall_sum / static_cast<double>(k_u16_m);
            std::printf("  qsa_prefill_u16 top_blocks=2048 mean_recall=%.5f: PASS\n", mean_recall);
            SEPPIA_TEST_CHECK(mean_recall > 0.99);
        }

        {
            const int pos0 = k_kv_len - k_q_tokens;
            const auto kh = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.35);
            const auto vh = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.35);
            const auto qh = randn_bf16(rng, static_cast<std::size_t>(k_q_tokens) * k_hq * k_d, 0.35);
            DeviceArray<uint16_t> d_k_in(to_bf16(kh)), d_v_in(to_bf16(vh)), d_q(to_bf16(qh));

            std::vector<int32_t> h_sel(static_cast<std::size_t>(k_q_tokens) * k_top);
            for (int qi = 0; qi < k_q_tokens; ++qi) {
                const int offset = (qi * 37) % (pos0 - k_top);
                for (int b = 0; b < k_top; ++b) {
                    h_sel[static_cast<std::size_t>(qi) * k_top + b] = offset + b;
                }
            }
            DeviceArray<int32_t> d_sel(h_sel);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(pos0)});

            for (const kv::Format fmt :
                 {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal42}) {
                PackedKv pkv(fmt, k_kv_len);
                pkv.pack(gpu, fmt, d_k_in.get(), d_v_in.get(), k_kv_len, 0);

                const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, k_kv_len, k_shape);
                DeviceArray<uint8_t> d_ws(std::max<std::size_t>(ws_b, 16));
                DeviceArray<uint16_t> d_out_u8(static_cast<std::size_t>(k_q_tokens) * k_hq * k_d);
                DeviceArray<uint16_t> d_out_ref(d_out_u8.count());

                attn::GqaPrefill pf{};
                pf.q = d_q.get();
                pf.format = fmt;
                pkv.bind(pf);
                pf.tokens = k_q_tokens;
                pf.pos0 = pos0;
                pf.kv_len = k_kv_len;
                pf.selected_blocks = d_sel.get();
                pf.top_blocks = k_top;
                pf.compress_ratio = k_cr;
                pf.budget_tokens = k_budget;
                pf.out = d_out_u8.get();
                pf.shape = k_shape;
                pf.scratch = ws_b > 0 ? d_ws.get() : nullptr;
                pf.scratch_bytes = ws_b;

                {
                    perf::RequestScope scope;
                    attn::gqa_prefill(pf, gpu.stream.get());
                    gpu.sync();
                    for (int i = 0; i < scope.note_count; ++i) {
                        const auto& tag = scope.notes[static_cast<std::size_t>(i)].tag;
                        SEPPIA_TEST_CHECK(tag != "gqa_i8tc_fallback" &&
                                          tag != "seal_unpack_fallback");
                    }
                }

                attn::GqaPrefill ref_pf = pf;
                ref_pf.pos0 = 0;
                ref_pf.pos_dev = d_pos.get();
                ref_pf.scratch = nullptr;
                ref_pf.scratch_bytes = 0;
                ref_pf.out = d_out_ref.get();
                attn::gqa_prefill(ref_pf, gpu.stream.get());
                gpu.sync();

                const auto got = bf16_download(d_out_u8);
                const auto ref = bf16_download(d_out_ref);
                const double rl2 = rel_l2(got, to_f64(ref));
                const double cos = cosine(got, to_f64(ref));
                const double max_rel = (fmt == kv::Format::fp8) ? 0.035 : 0.015;
                std::printf("  gqa_prefill_sparse top_blocks=2048 %s rel_l2=%.5f cos=%.6f\n",
                            std::string(kv::name_of(fmt)).c_str(), rl2, cos);
                SEPPIA_TEST_CHECK(rl2 < max_rel && cos > 0.999);
            }
        }
    }
    vram.check_clean("gqa_and_qsa_u16_top_blocks_2048");
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_gqa_qsa", [&] {
        GpuContext gpu;
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) { run_benchmarks(gpu); return; }
        const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
        std::printf("L0 kernels_gqa_qsa (head_dim=%d q=%d kv=%d fast=%d)\n", k_d, k_hq, k_hkv,
                    int(fast));
        test_gqa_prefill_sparse_i8tc_vs_fp64_oracle(gpu, fast);
        test_qsa_radix_tie_shortcircuit_deterministic(gpu);
        test_qsa_wave_r6a_dispatch_and_slots(gpu, fast);
        test_qsa_select_dynamic_aux(gpu);
        test_gqa_prefill_sparse_long_ctx_300k_1m_i8_fp8(gpu);
        test_gqa_prefill_sparse_bitmap_vs_hash_exact_parity(gpu);
        test_gqa_and_qsa_u16_top_blocks_2048(gpu);
        if (fast) return;

        struct DenseCase { kv::Format fmt; int ctx, m; bool gate, inter, pos_dev; uint64_t seed; };
        for (const DenseCase& c : {
                 DenseCase{kv::Format::bf16, 192, 1, false, false, false, 101},
                 {kv::Format::bf16, 1050, 1, true, false, false, 111},
                 {kv::Format::bf16, 517, 8, true, true, true, 102},
                 {kv::Format::fp8, 517, 1, true, false, false, 103},
                 {kv::Format::fp8, 517, 8, true, true, true, 104},
                 {kv::Format::int8, 517, 1, true, false, false, 112},
                 {kv::Format::int8, 517, 8, true, true, true, 113},
                 {kv::Format::seal2, 540, 1, true, false, false, 105},
                 {kv::Format::seal2, 540, 8, true, true, true, 106},
                 {kv::Format::seal3, 540, 1, false, false, false, 107},
                 {kv::Format::seal3, 540, 8, true, true, true, 108},
                 {kv::Format::seal4, 540, 7, true, true, true, 109},
                 {kv::Format::seal42, 540, 8, true, true, false, 110},
             }) {
            test_gqa_dense_format(gpu, c.fmt, c.ctx, c.m, c.gate, c.inter, c.pos_dev, c.seed);
        }

        struct SparseDec { kv::Format fmt; int m, ctx, budget; uint64_t seed; };
        for (const SparseDec& c : {
                 SparseDec{kv::Format::bf16, 1, 145, 256, 200}, {kv::Format::bf16, 8, 613, 256, 201},
                 {kv::Format::fp8, 1, 613, 256, 202}, {kv::Format::int8, 1, 613, 256, 207},
                 {kv::Format::int8, 8, 613, 256, 208}, {kv::Format::seal2, 8, 613, 256, 203},
                 {kv::Format::seal3, 1, 613, 256, 204}, {kv::Format::seal4, 7, 613, 256, 206},
             }) {
            test_qsa_indexer_and_sparse_decode(gpu, c.fmt, c.m, c.ctx, c.budget, c.seed);
        }

        struct GridCase { int m, nb, budget; uint64_t seed; };
        for (const GridCase& c : {GridCase{1, 6144, 256, 250}, {7, 17000, 256, 251}, {8, 17000, 256, 252}}) {
            test_qsa_persistent_grid_stride(gpu, c.m, c.nb, c.budget, c.seed);
        }

        struct ExactCase { const char* tag; int m, nb, top, tie; uint64_t seed; bool sort; };
        for (const ExactCase& c : {
                 ExactCase{"multi_cta", 4, 20000, 512, 0, 260, true},
                 {"radix_fallback_single", 2, 5000, 512, 1, 261, true},
                 {"radix_fallback_multi", 4, 20000, 512, 1, 262, true},
                 {"cand_eq_ties", 4, 20000, 512, 2, 263, true},
                 {"radix_fallback_prefill_rows", 512, 20000, 512, 1, 264, true},
                 {"cand_eq_ties_prefill_rows", 512, 20000, 512, 2, 265, true},
                 {"all_zero_multi_cta", 8, 20000, 512, 3, 266, true},
                 {"radix_fallback_m48", 48, 20000, 512, 1, 289, true},
                 {"cand_eq_ties_m48", 48, 20000, 512, 2, 290, true},
                 {"all_zero_m48", 48, 20000, 512, 3, 291, true},
                 {"radix_fallback_m64", 64, 20000, 512, 1, 292, true},
                 {"cand_eq_ties_m64", 64, 20000, 512, 2, 293, true},
                 {"all_zero_m64", 64, 20000, 512, 3, 294, true},
                 {"small_300_unsorted", 4, 300, 512, 0, 275, false},
                 {"small_594_sorted", 8, 594, 512, 0, 267, true},
                 {"small_594_unsorted", 8, 594, 512, 0, 268, false},
                 {"small_594_ties_sorted", 64, 594, 512, 1, 269, true},
                 {"small_594_ties_unsorted", 64, 594, 512, 2, 270, false},
                 {"small_2048_ties_unsorted", 16, 2048, 512, 2, 271, false},
                 {"small_594_all_zero", 8, 594, 512, 3, 272, false},
                 {"large_5000_asc_ids", 4, 5000, 512, 0, 273, false},
                 {"sampled_8192_top2048", 4, 8192, 2048, 0, 289, false},
                 {"sampled_8192_top2048_sorted", 2, 8192, 2048, 0, 290, true},
                 {"sampled_8192_top2048_ties", 4, 8192, 2048, 2, 291, false},
                 {"sampled_8192_top2048_all_zero", 2, 8192, 2048, 3, 292, false},
                 {"sampled_16384_top2048", 4, 16384, 2048, 0, 293, false},
                 {"multi_20000_asc_ids", 4, 20000, 512, 0, 274, false},
                 {"decode_224k_m1", 1, 57344, 512, 0, 276, false},
                 {"decode_224k_m1_ties", 1, 57344, 512, 2, 277, false},
                 {"prefill_u16_300", 64, 300, 512, 0, 278, false},
                 {"prefill_u16_594_ties", 64, 594, 512, 1, 279, false},
                 {"prefill_u16_2048_ties", 64, 2048, 512, 2, 280, false},
                 {"prefill_u16_5000_ties", 128, 5000, 512, 1, 281, false},
                 {"prefill_u16_20000_ties", 64, 20000, 512, 2, 283, false},
                 {"prefill_u16_5000_all_zero", 64, 5000, 512, 3, 284, false},
             }) {
            test_qsa_fused_topk_exact(gpu, c.tag, c.m, c.nb, c.top, c.tie, c.seed, c.sort);
        }
        test_qsa_prefill_u16_gaussian_and_paged(gpu, false, 285);
        test_qsa_prefill_u16_gaussian_and_paged(gpu, true, 286);
        test_gqa_sparse_softmax_tile_skip(gpu, kv::Format::fp8, 287);
        test_gqa_sparse_softmax_tile_skip(gpu, kv::Format::int8, 288);

        struct SparsePre { kv::Format fmt; int ctx, pos0, budget; bool gate; uint64_t seed; };
        for (const SparsePre& c : {
                 SparsePre{kv::Format::bf16, 333, 0, 256, true, 301},
                 {kv::Format::bf16, 405, 368, 256, false, 302},
                 {kv::Format::fp8, 333, 0, 256, true, 303},
                 {kv::Format::fp8, 405, 368, 256, false, 316},
                 {kv::Format::int8, 333, 0, 256, true, 312},
                 {kv::Format::int8, 405, 368, 256, false, 313},
                 {kv::Format::seal2, 333, 0, 256, true, 304},
                 {kv::Format::seal3, 405, 368, 256, true, 305},
             }) {
            test_qsa_tc_and_sparse_prefill(gpu, c.fmt, c.ctx, c.pos0, c.budget, c.gate, c.seed);
        }
        test_gqa_seal_long_sparse_unpack(gpu, kv::Format::seal2, 17000, 306);
        test_gqa_seal_long_sparse_unpack(gpu, kv::Format::seal4, 17000, 307);
        test_gqa_sparse_prod_budget(gpu, kv::Format::bf16, 8448, 8192, true, 308);
        test_gqa_sparse_prod_budget(gpu, kv::Format::fp8, 8448, 8192, true, 309);
        test_gqa_sparse_prod_budget(gpu, kv::Format::int8, 8448, 8192, true, 314);
        test_gqa_sparse_prod_budget(gpu, kv::Format::bf16, 2176, 1920, false, 310);
        test_gqa_sparse_prod_budget(gpu, kv::Format::fp8, 2176, 1920, false, 311);
        test_gqa_sparse_prod_budget(gpu, kv::Format::int8, 2176, 1920, false, 315);
        test_gqa_sparse_overlap(gpu, kv::Format::bf16, 8448, 8192, 317);
        test_gqa_sparse_overlap(gpu, kv::Format::fp8, 8448, 8192, 319);
        test_gqa_sparse_overlap(gpu, kv::Format::int8, 8448, 8192, 320);
        test_gqa_sparse_overlap(gpu, kv::Format::seal4, 17003, 16968, 318);
        test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal2, 401);
        test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal3, 402);
        test_gqa_seal_step_multilayer(gpu, kv::Format::seal2, 17, 420);
        test_gqa_seal_step_multilayer(gpu, kv::Format::seal42, 17, 421);

        struct ShortCase { kv::Format fmt; int ctx, m; bool pos_dev; uint64_t seed; };
        for (const ShortCase& c : {
                 ShortCase{kv::Format::seal2, 64, 1, true, 403}, {kv::Format::seal2, 128, 8, true, 404},
                 {kv::Format::seal2, 256, 8, false, 405}, {kv::Format::bf16, 128, 8, true, 406},
                 {kv::Format::bf16, 16, 1, false, 407}, {kv::Format::bf16, 17, 2, true, 408},
                 {kv::Format::fp8, 46, 1, true, 409}, {kv::Format::fp8, 256, 1, true, 410},
                 {kv::Format::fp8, 257, 1, true, 411}, {kv::Format::fp8, 46, 8, true, 412},
                 {kv::Format::fp8, 256, 8, true, 413}, {kv::Format::fp8, 257, 8, true, 414},
                 {kv::Format::int8, 46, 1, true, 415}, {kv::Format::int8, 256, 1, true, 416},
                 {kv::Format::int8, 257, 1, true, 417}, {kv::Format::int8, 46, 8, true, 418},
                 {kv::Format::int8, 256, 8, true, 419}, {kv::Format::int8, 257, 8, true, 422},
             }) {
            test_gqa_short_ctx_decode(gpu, c.fmt, c.ctx, c.m, c.pos_dev, c.seed);
        }

        test_gqa_int8_outliers_vs_fp8(gpu, 450);
        test_gqa_int8_compact_append_and_fail_closed(gpu, 451);

        run_qsa_batch_append_parity(gpu, 2, 4, 9, 8, {2, 1, 5, 3, 4}, false, 430);
        run_qsa_batch_append_parity(gpu, 4, 4, 9, 8, {2, 1, 5, 3, 4}, false, 431);
        test_gqa_compact_and_restore_seal(gpu, kv::Format::seal2, 440);
        test_gqa_compact_and_restore_seal(gpu, kv::Format::seal42, 441);
        test_gqa_pack_and_index_append_seal(gpu, 442);
        test_gqa_decode_188sm_and_pdl(gpu, 443);
        test_gqa_seal_win_copy_backup_restore(gpu, 444);
        run_qsa_batch_append_parity(gpu, 4, 4, 17, 32, {32, 7, 1, 32, 19, 32}, true, 445);
        test_qsa_speculative_append_save_tail_false(gpu, 446);
        test_gqa_outlier_dynamic_range(gpu);
        test_qsa_wide_tree_paged_tie_parity(gpu);
        test_qsa_long_ctx_pos_dev_wide_select(gpu, 310000, 33);
        test_gqa_paged_seal_b2_and_wide_commit(gpu, 461);
        test_gqa_head_dim_128_and_swa(gpu, 470);
        test_gqa_tree_64_and_linear_m64(gpu);
    });
}
