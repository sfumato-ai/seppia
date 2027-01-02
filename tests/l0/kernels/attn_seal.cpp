#include "core/os.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "l0_harness.h"
#include "models/inkling2/arch.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test {
void launch_seal_lut_table(uint16_t* out_dev, cudaStream_t stream);
void launch_seal_viterbi_b2_80(const float* z_dev, uint32_t* out_dev, int num_vecs,
                               cudaStream_t stream);
void launch_seal_viterbi_b2_128(const float* z_dev, uint32_t* out_dev, int num_vecs,
                                cudaStream_t stream);
}  // namespace seppia::test

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_gqa = attn::k_gqa;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_rd = attn::k_rel_dim;
constexpr int k_re = attn::k_rel_extent;
constexpr int k_cols = attn::k_proj_cols_full;
constexpr int k_p = kv::k_seal_sink_tokens;
constexpr int k_w_ring = kv::k_seal_ring_tokens;
constexpr int k_blk = kv::k_seal_block_tokens;
constexpr uint64_t k_sign_lo = 0x2638575833613CF3ULL;
constexpr uint64_t k_sign_hi = 0x1D8EB24658C92DBFULL;

constexpr std::array<uint16_t, 64> k_cptc10_tab64 = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

double cptc10_lut(uint32_t w) noexcept {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    const uint16_t bits = (h < 64u) ? k_cptc10_tab64[h]
                                    : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
    return static_cast<double>(f16_to_f32(bits));
}

double seal_sign(int d) noexcept {
    const uint64_t m = (d < 64) ? k_sign_lo : k_sign_hi;
    return ((m >> (d & 63)) & 1ULL) ? 1.0 : -1.0;
}

void fwht128_cpu(std::array<double, k_d>& x) noexcept {
    for (int len = 1; len < k_d; len <<= 1) {
        for (int i = 0; i < k_d; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

std::array<double, k_d> rotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x{};
    for (int d = 0; d < k_d; ++d) x[d] = in[d] * seal_sign(d) * s;
    fwht128_cpu(x);
    return x;
}

std::array<double, k_d> unrotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x = in;
    fwht128_cpu(x);
    for (int d = 0; d < k_d; ++d) x[d] *= seal_sign(d) * s;
    return x;
}

int bits_of(kv::Format fmt, bool is_val) noexcept {
    switch (fmt) {
        case kv::Format::seal4:  return 4;
        case kv::Format::seal42: return is_val ? 2 : 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal2:  return 2;
        default: return 0;
    }
}

std::array<double, k_d> decode_sealed_row(const std::vector<uint8_t>& cache,
                                          const std::vector<uint8_t>& aux, int b, bool is_val,
                                          int bi, int g, int slot) {
    const std::size_t blk_bytes = static_cast<std::size_t>(b * 256 + 32);
    const uint8_t* blk = cache.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * blk_bytes;
    const uint8_t* ab = aux.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * 144;

    uint16_t a_bits = 0;
    std::memcpy(&a_bits, blk + b * 256 + 2 * slot, 2);
    const double a = static_cast<double>(bf16_to_f32(a_bits));

    uint16_t m_bits = 0;
    std::memcpy(&m_bits, ab + 128 + (is_val ? 2 : 0), 2);
    const double m = static_cast<double>(bf16_to_f32(m_bits));
    const uint8_t* u_ptr = ab + (is_val ? 64 : 0);

    std::vector<uint32_t> words(4 * b, 0u);
    std::memcpy(words.data(), blk + slot * b * 16, static_cast<std::size_t>(4 * b) * 4);
    const int nbits = 128 * b;

    std::array<double, k_d> out{};
    for (int d = 0; d < k_d; ++d) {
        uint32_t w = 0u;
        for (int i = 0; i < 10; ++i) {
            const int bit = (b * d + i) % nbits;
            w |= ((words[bit >> 5] >> (bit & 31)) & 1u) << i;
        }
        const int u = (u_ptr[d >> 1] >> (4 * (d & 1))) & 0xF;
        out[d] = a * cptc10_lut(w) + m * static_cast<double>(u - 8);
    }
    return out;
}

std::array<double, k_d> read_3region_row_cut(const std::vector<uint8_t>& cache,
                                             const std::vector<uint8_t>& aux,
                                             const std::vector<uint16_t>& sink,
                                             const std::vector<uint16_t>& win, kv::Format fmt,
                                             bool is_val, int m_cut, int g, int pos) {
    std::array<double, k_d> out{};
    if (pos < k_p) {
        const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
        for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(sink[off + d]));
        return out;
    }
    if (pos < m_cut) {
        return decode_sealed_row(cache, aux, bits_of(fmt, is_val), is_val, pos / k_blk, g,
                                 pos % k_blk);
    }
    const int rslot = (pos - k_p) & (k_w_ring - 1);
    const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
    for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(win[off + d]));
    return out;
}

std::array<double, k_d> read_3region_row(const std::vector<uint8_t>& cache,
                                         const std::vector<uint8_t>& aux,
                                         const std::vector<uint16_t>& sink,
                                         const std::vector<uint16_t>& win, kv::Format fmt,
                                         bool is_val, int n_total, int g, int pos) {
    return read_3region_row_cut(cache, aux, sink, win, fmt, is_val, kv::seal_boundary(n_total), g,
                                pos);
}

void pack_sealed_chunk(const GpuContext& ctx, kv::Format fmt, const void* k_in, const void* v_in,
                       int tokens, int pos0, void* k_cache, void* v_cache, void* aux_cache,
                       void* k_sink, void* v_sink, void* k_win, void* v_win) {
    attn::PackKv pk{};
    pk.format = fmt;
    pk.k = k_in;
    pk.v = v_in;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.k_cache = k_cache;
    pk.v_cache = v_cache;
    pk.aux_cache = aux_cache;
    pk.k_sink = k_sink;
    pk.v_sink = v_sink;
    pk.k_win = k_win;
    pk.v_win = v_win;
    attn::pack_kv(pk, ctx.stream.get());
}

bool test_pack_and_seal_step(const GpuContext& ctx, Rng& rng, bool fast) {
    const int total = fast ? 176 : 600;
    const int chunk0 = fast ? 135 : 237;
    const int chunk1 = total - chunk0;
    const int test_bi = fast ? 8 : 24;
    std::vector<float> kh(static_cast<std::size_t>(total) * k_hkv * k_d);
    std::vector<float> vh(static_cast<std::size_t>(total) * k_hkv * k_d);
    for (int t = 0; t < total; ++t) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                const double mu_k = 1.2 * std::sin(0.11 * d + g);
                const double mu_v = 0.5 * std::cos(0.07 * d + g);
                const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                kh[idx] = round_bf16_f32(static_cast<float>(mu_k + 0.4 * rng.normal()));
                vh[idx] = round_bf16_f32(static_cast<float>(mu_v + 0.6 * rng.normal()));
            }
        }
    }
    const std::vector<uint16_t> k_bf16 = to_bf16(kh);
    const std::vector<uint16_t> v_bf16 = to_bf16(vh);

    double prev_k_mse = 0.0;
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec sp = kv::spec(fmt);
        const std::size_t nblks = kv::blocks(fmt, total);
        DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
        DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
        DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
        dk.zero(ctx.stream.get());
        dv.zero(ctx.stream.get());
        da.zero(ctx.stream.get());
        dks.zero(ctx.stream.get());
        dvs.zero(ctx.stream.get());
        dkw.zero(ctx.stream.get());
        dvw.zero(ctx.stream.get());

        const std::size_t c0_elems = static_cast<std::size_t>(chunk0) * k_hkv * k_d;
        DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + c0_elems,
                                                            k_bf16.size() - c0_elems));
        DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + c0_elems,
                                                            v_bf16.size() - c0_elems));

        pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), chunk0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), chunk1, chunk0, dk.get(), dv.get(),
                          da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();

        const auto hk = dk.download();
        const auto hv = dv.download();
        const auto ha = da.download();

        double k_mse = 0.0;
        double v_mse = 0.0;
        std::size_t cnt = 0;
        for (int t = k_p; t < (total / k_blk) * k_blk; ++t) {
            for (int g = 0; g < k_hkv; ++g) {
                std::array<double, k_d> rk{}, rv{};
                for (int d = 0; d < k_d; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                    rk[d] = kh[idx];
                    rv[d] = vh[idx];
                }
                const auto exp_k = rotate_seal_cpu(rk);
                const auto exp_v = rotate_seal_cpu(rv);
                const auto got_k = decode_sealed_row(hk, ha, bits_of(fmt, false), false, t / k_blk, g, t % k_blk);
                const auto got_v = decode_sealed_row(hv, ha, bits_of(fmt, true), true, t / k_blk, g, t % k_blk);
                for (int d = 0; d < k_d; ++d) {
                    k_mse += (got_k[d] - exp_k[d]) * (got_k[d] - exp_k[d]);
                    v_mse += (got_v[d] - exp_v[d]) * (got_v[d] - exp_v[d]);
                    ++cnt;
                }
            }
        }
        k_mse /= static_cast<double>(cnt);
        v_mse /= static_cast<double>(cnt);
        std::printf("PASS pack_seal %s: k_mse=%.6f v_mse=%.6f\n",
                    std::string(kv::name_of(fmt)).c_str(), k_mse, v_mse);
        if (fmt == kv::Format::seal4) {
            SEPPIA_TEST_CHECK(k_mse < 0.005 && v_mse < 0.01);
        } else if (fmt == kv::Format::seal42) {
            SEPPIA_TEST_CHECK(std::fabs(k_mse - prev_k_mse) < 1e-9);
            SEPPIA_TEST_CHECK(v_mse < 0.08);
        } else if (fmt == kv::Format::seal3) {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.02);
        } else {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.06);
        }
        prev_k_mse = k_mse;

        DeviceArray<uint8_t> dk_step(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv_step(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da_step(nblks * k_hkv * sp.aux_block_bytes);
        dk_step.zero(ctx.stream.get());
        dv_step.zero(ctx.stream.get());
        da_step.zero(ctx.stream.get());
        DeviceArray<int64_t> dpos(1);
        for (int s = 0; s < 16; s += 4) {
            const int64_t p0_step =
                static_cast<int64_t>(test_bi) * k_blk + kv::k_seal_distance_tokens + s;
            dpos.upload(std::vector<int64_t>{p0_step});
            attn::SealStep ss{};
            ss.format = fmt;
            ss.pos = dpos.get();
            ss.m = 4;
            ss.full_visits = fast ? 1 : seppia::models::inkling2::k_full_visits;
            for (int fi = 0; fi < ss.full_visits; ++fi) {
                ss.k_cache[fi] = dk_step.get();
                ss.v_cache[fi] = dv_step.get();
                ss.aux_cache[fi] = da_step.get();
                ss.k_win[fi] = dkw.get();
                ss.v_win[fi] = dvw.get();
            }
            attn::seal_step(ss, ctx.stream.get());
            ctx.sync();
        }
        const auto hks_step = dk_step.download();
        const auto hvs_step = dv_step.download();
        const auto has_step = da_step.download();
        const int bi = test_bi;
        const std::size_t k_off = static_cast<std::size_t>(bi) * k_hkv * sp.k_block_bytes;
        const std::size_t v_off = static_cast<std::size_t>(bi) * k_hkv * sp.v_block_bytes;
        const std::size_t a_off = static_cast<std::size_t>(bi) * k_hkv * sp.aux_block_bytes;
        SEPPIA_TEST_CHECK(std::memcmp(hk.data() + k_off, hks_step.data() + k_off,
                                      k_hkv * sp.k_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(hv.data() + v_off, hvs_step.data() + v_off,
                                      k_hkv * sp.v_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(ha.data() + a_off, has_step.data() + a_off,
                                      k_hkv * sp.aux_block_bytes) == 0);
    }
    return true;
}

bool test_compact_seal(const GpuContext& ctx) {
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    std::vector<uint16_t> hks(dks.count()), hvs(dvs.count()), hkw(dkw.count()), hvw(dvw.count());
    for (std::size_t i = 0; i < hks.size(); ++i) {
        hks[i] = static_cast<uint16_t>((i * 17 + 3) & 0xFFFFu);
        hvs[i] = static_cast<uint16_t>((i * 31 + 5) & 0xFFFFu);
    }
    for (std::size_t i = 0; i < hkw.size(); ++i) {
        hkw[i] = static_cast<uint16_t>((i * 23 + 7) & 0xFFFFu);
        hvw[i] = static_cast<uint16_t>((i * 29 + 11) & 0xFFFFu);
    }
    dks.upload(hks);
    dvs.upload(hvs);
    dkw.upload(hkw);
    dvw.upload(hvw);

    DeviceArray<uint8_t> dummy(16);
    attn::CompactKv ck{};
    ck.format = kv::Format::seal2;
    ck.window = 0;
    ck.pos0 = 124;
    ck.m = 8;
    ck.path_len = 4;
    ck.path[0] = 0;
    ck.path[1] = 2;
    ck.path[2] = 5;
    ck.path[3] = 7;
    ck.k_cache = dummy.get();
    ck.v_cache = dummy.get();
    ck.k_sink = dks.get();
    ck.v_sink = dvs.get();
    ck.k_win = dkw.get();
    ck.v_win = dvw.get();
    attn::compact_kv(ck, ctx.stream.get());
    ctx.sync();

    const auto got_ks = dks.download();
    const auto got_vs = dvs.download();
    const auto got_kw = dkw.download();
    const auto got_vw = dvw.download();
    auto read_orig = [&](const std::vector<uint16_t>& s, const std::vector<uint16_t>& w, int g,
                         int pos, int d) {
        if (pos < k_p) return s[(static_cast<std::size_t>(g) * k_p + pos) * k_d + d];
        return w[(static_cast<std::size_t>(g) * k_w_ring + ((pos - k_p) & (k_w_ring - 1))) * k_d + d];
    };
    for (int k = 0; k < 4; ++k) {
        const int src_p = 124 + ck.path[k];
        const int dst_p = 124 + k;
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                SEPPIA_TEST_EQ(read_orig(got_ks, got_kw, g, dst_p, d),
                               read_orig(hks, hkw, g, src_p, d));
                SEPPIA_TEST_EQ(read_orig(got_vs, got_vw, g, dst_p, d),
                               read_orig(hvs, hvw, g, src_p, d));
            }
        }
    }
    std::printf("PASS compact_seal straddle pos0=124 path=[0,2,5,7]\n");
    return true;
}

struct PackedDecodeCache {
    kv::Format fmt = kv::Format::seal4;
    int sealed_tokens = 0;
    int cap = 0;
    DeviceArray<uint8_t> dk;
    DeviceArray<uint8_t> dv;
    DeviceArray<uint8_t> da;
    DeviceArray<uint16_t> dks;
    DeviceArray<uint16_t> dvs;
    DeviceArray<uint16_t> dkw;
    DeviceArray<uint16_t> dvw;

    PackedDecodeCache(const GpuContext& ctx, Rng& rng, kv::Format format, int seal_toks,
                      int cap_tokens)
        : fmt(format),
          sealed_tokens(seal_toks),
          cap(cap_tokens),
          dk(kv::blocks(format, cap_tokens) * k_hkv * kv::spec(format).k_block_bytes),
          dv(kv::blocks(format, cap_tokens) * k_hkv * kv::spec(format).v_block_bytes),
          da(kv::blocks(format, cap_tokens) * k_hkv * kv::spec(format).aux_block_bytes),
          dks(static_cast<std::size_t>(k_hkv) * k_p * k_d),
          dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d),
          dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d),
          dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d) {
        dk.zero(ctx.stream.get());
        dv.zero(ctx.stream.get());
        da.zero(ctx.stream.get());
        dks.zero(ctx.stream.get());
        dvs.zero(ctx.stream.get());
        const std::vector<float> kh =
            randn_bf16(rng, static_cast<std::size_t>(sealed_tokens) * k_hkv * k_d, 0.5);
        const std::vector<float> vh =
            randn_bf16(rng, static_cast<std::size_t>(sealed_tokens) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> dk_in(to_bf16(kh));
        DeviceArray<uint16_t> dv_in(to_bf16(vh));
        pack_sealed_chunk(ctx, fmt, dk_in.get(), dv_in.get(), sealed_tokens, 0, dk.get(), dv.get(),
                          da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
        const std::vector<float> wk =
            randn_bf16(rng, static_cast<std::size_t>(k_hkv) * k_w_ring * k_d, 0.5);
        const std::vector<float> wv =
            randn_bf16(rng, static_cast<std::size_t>(k_hkv) * k_w_ring * k_d, 0.5);
        dkw.upload(to_bf16(wk));
        dvw.upload(to_bf16(wv));
        ctx.sync();
    }
};

bool run_decode_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int p0, int m, bool tree,
                     bool poison_straddle_win = false,
                     const PackedDecodeCache* prepacked = nullptr) {
    const int cap = (prepacked != nullptr) ? prepacked->cap : (p0 + m + 32);
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, cap);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

    if (prepacked != nullptr) {
        SEPPIA_TEST_CHECK(prepacked->fmt == fmt);
        SEPPIA_TEST_CHECK(prepacked->cap >= p0 + m + 32);
        SEPPIA_TEST_CHECK(kv::seal_boundary(p0 + m) <= (prepacked->sealed_tokens / k_blk) * k_blk);
        CUDA_CHECK(cudaMemcpyAsync(dk.get(), prepacked->dk.get(), dk.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dv.get(), prepacked->dv.get(), dv.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(da.get(), prepacked->da.get(), da.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dks.get(), prepacked->dks.get(), dks.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dvs.get(), prepacked->dvs.get(), dvs.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dkw.get(), prepacked->dkw.get(), dkw.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dvw.get(), prepacked->dvw.get(), dvw.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        ctx.sync();
    } else {
        dk.zero(ctx.stream.get());
        dv.zero(ctx.stream.get());
        da.zero(ctx.stream.get());
        dks.zero(ctx.stream.get());
        dvs.zero(ctx.stream.get());
        dkw.zero(ctx.stream.get());
        dvw.zero(ctx.stream.get());
        if (p0 > 0) {
            std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
            std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
            DeviceArray<uint16_t> dk_in(to_bf16(kh));
            DeviceArray<uint16_t> dv_in(to_bf16(vh));
            pack_sealed_chunk(ctx, fmt, dk_in.get(), dv_in.get(), p0, 0, dk.get(), dv.get(), da.get(),
                              dks.get(), dvs.get(), dkw.get(), dvw.get());
            ctx.sync();
        }
    }
    if (p0 > 0 && poison_straddle_win && p0 >= k_p + k_blk) {
        const int cut0 = kv::seal_boundary(p0);
        auto hkw_p = dkw.download();
        auto hvw_p = dvw.download();
        for (int g = 0; g < k_hkv; ++g) {
            for (int t = cut0; t < std::min(p0, cut0 + k_blk); ++t) {
                const int rslot = (t - k_p) & (k_w_ring - 1);
                const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    hkw_p[off + d] ^= 0x8000u;
                    hvw_p[off + d] ^= 0x8000u;
                }
            }
        }
        dkw.upload(hkw_p);
        dvw.upload(hvw_p);
    }

    const auto hk_before = dk.download();
    const auto hv_before = dv.download();
    const auto ha_before = da.download();
    const auto hks_before = dks.download();
    const auto hvs_before = dvs.download();
    const auto hkw_before = dkw.download();
    const auto hvw_before = dvw.download();

    const std::vector<float> proj = randn(rng, static_cast<std::size_t>(m) * k_cols, 0.4);
    const std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    const std::vector<float> r_scale = randn(rng, k_hq * k_rd, 0.3, 1.0);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> k_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> v_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> conv_k = randn(rng, 3 * k_hkv * k_d, 0.3);
    const std::vector<float> conv_v = randn(rng, 3 * k_hkv * k_d, 0.3);

    std::vector<uint64_t> tmask(m, 0ULL);
    std::vector<int8_t> pdelta(m, 0);
    if (tree) {
        const uint64_t pat[8] = {0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0x85};
        const int8_t del[8] = {0, 1, 1, 2, 2, 2, 3, 2};
        for (int i = 0; i < m; ++i) {
            tmask[i] = pat[i];
            pdelta[i] = del[i];
        }
    }

    DeviceArray<float> d_proj(proj), d_qs(q_scale), d_rs(r_scale), d_rp(rel_proj);
    DeviceArray<float> d_kc(k_conv), d_vc(v_conv), d_ck(conv_k), d_cv(conv_v);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{p0});
    DeviceArray<uint64_t> d_tmask(tmask);
    DeviceArray<int8_t> d_pdelta(pdelta);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * k_hq * k_d);

    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, m, cap, fmt);
    DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
    auto d_cnt = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode dec{};
    dec.proj = d_proj.get();
    dec.m = m;
    dec.q_scale = d_qs.get();
    dec.r_scale = d_rs.get();
    dec.rel_proj = d_rp.get();
    dec.k_conv = d_kc.get();
    dec.v_conv = d_vc.get();
    dec.conv_k_state = d_ck.get();
    dec.conv_v_state = d_cv.get();
    dec.k_cache = dk.get();
    dec.v_cache = dv.get();
    dec.aux_cache = da.get();
    dec.k_sink = dks.get();
    dec.v_sink = dvs.get();
    dec.k_win = dkw.get();
    dec.v_win = dvw.get();
    dec.format = fmt;
    dec.cache_rows = cap;
    dec.pos = d_pos.get();
    dec.window = 0;
    dec.log_scaling = true;
    dec.tree_mask = tree ? d_tmask.get() : nullptr;
    dec.pos_delta = tree ? d_pdelta.get() : nullptr;
    dec.workspace = attn::Workspace{d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};
    dec.out = d_out.get();

    attn::decode(dec, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(d_out);
    const auto hks_after = dks.download();
    const auto hvs_after = dvs.download();
    const auto hkw_after = dkw.download();
    const auto hvw_after = dvw.download();

    std::vector<double> ref(got.size(), 0.0);
    auto tau_of = [&](int pos) {
        return 1.0 + 0.1 * std::log(std::max(static_cast<double>(pos + 1) / 8192.0, 1.0));
    };
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_own(m), v_own(m);
        for (int i = 0; i < m; ++i) {
            const int pos = p0 + i;
            if (pos < k_p) {
                const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_own[i][d] = bf16_to_f32(hks_after[off + d]);
                    v_own[i][d] = bf16_to_f32(hvs_after[off + d]);
                }
            } else {
                const int rslot = (pos - k_p) & (k_w_ring - 1);
                const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_own[i][d] = bf16_to_f32(hkw_after[off + d]);
                    v_own[i][d] = bf16_to_f32(hvw_after[off + d]);
                }
            }
        }
        for (int ti = 0; ti < m; ++ti) {
            const int qpos = p0 + (tree ? static_cast<int>(pdelta[ti]) : ti);
            const int m_cut_row = kv::seal_decode_boundary(p0, qpos);
            std::vector<std::array<double, k_d>> k_all(p0 + m), v_all(p0 + m);
            for (int t = 0; t < p0; ++t) {
                k_all[t] = read_3region_row_cut(hk_before, ha_before, hks_before, hkw_before, fmt,
                                                false, m_cut_row, g, t);
                v_all[t] = read_3region_row_cut(hv_before, ha_before, hvs_before, hvw_before, fmt,
                                                true, m_cut_row, g, t);
            }
            for (int i = 0; i < m; ++i) {
                k_all[p0 + i] = k_own[i];
                v_all[p0 + i] = v_own[i];
            }
            const double tau = tau_of(qpos);
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                double ss = 0.0;
                for (int d = 0; d < k_d; ++d) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + hq * k_d + d]) *
                                     q_scale[hq * k_d + d];
                    qv[d] = v;
                    ss += v * v;
                }
                const double cf = std::min(1.0, 22.627416997969522 / (std::sqrt(ss) + 1e-6));
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(qv[d] * cf)) * tau));
                }
                const auto qrot = rotate_seal_cpu(qv);

                std::array<double, k_rd> rv{};
                double rss = 0.0;
                for (int k = 0; k < k_rd; ++k) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + 6144 + hq * k_rd + k]) *
                                     r_scale[hq * k_rd + k];
                    rv[k] = v;
                    rss += v * v;
                }
                const double rcf = std::min(1.0, 8.0 / (std::sqrt(rss) + 1e-6));
                for (int k = 0; k < k_rd; ++k) {
                    rv[k] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(rv[k] * rcf)) * tau));
                }

                const double sink_logit = proj[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(p0 + m, -1e30);
                for (int j = 0; j < p0 + m; ++j) {
                    int dist = 0;
                    bool ok_j = false;
                    if (j < p0) {
                        dist = qpos - j;
                        ok_j = true;
                    } else {
                        const int ji = j - p0;
                        if (tree) {
                            dist = static_cast<int>(pdelta[ti]) - static_cast<int>(pdelta[ji]);
                            ok_j = (((tmask[ti] >> ji) & 1u) != 0u) && dist >= 0;
                        } else {
                            dist = ti - ji;
                            ok_j = (ji <= ti);
                        }
                    }
                    if (!ok_j) continue;
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) rb += rv[k] * rel_proj[k * k_re + dist];
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j < p0 + m; ++j) {
                    if (scores[j] < -1e20) continue;
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "decode_seal %s p0=%d m=%d tree=%d",
                  std::string(kv::name_of(fmt)).c_str(), p0, m, tree ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

bool run_prefill_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int pos0, int t_len,
                      bool fused_rel, const PackedDecodeCache* prepacked_base = nullptr) {
    const int n_total = pos0 + t_len;
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, n_total);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    dk.zero(ctx.stream.get());
    dv.zero(ctx.stream.get());
    da.zero(ctx.stream.get());
    dks.zero(ctx.stream.get());
    dvs.zero(ctx.stream.get());
    dkw.zero(ctx.stream.get());
    dvw.zero(ctx.stream.get());

    if (prepacked_base != nullptr) {
        SEPPIA_TEST_CHECK(prepacked_base->fmt == fmt);
        const int sink_blks = k_p / k_blk;
        const int base_seal_blks = prepacked_base->sealed_tokens / k_blk - sink_blks;
        SEPPIA_TEST_CHECK(base_seal_blks > 0);
        const std::size_t k_blk_stride = static_cast<std::size_t>(k_hkv) * sp.k_block_bytes;
        const std::size_t v_blk_stride = static_cast<std::size_t>(k_hkv) * sp.v_block_bytes;
        const std::size_t a_blk_stride = static_cast<std::size_t>(k_hkv) * sp.aux_block_bytes;
        const int copy_blks = std::min(static_cast<int>(nblks), sink_blks + base_seal_blks);
        CUDA_CHECK(cudaMemcpyAsync(dk.get(), prepacked_base->dk.get(),
                                   static_cast<std::size_t>(copy_blks) * k_blk_stride,
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dv.get(), prepacked_base->dv.get(),
                                   static_cast<std::size_t>(copy_blks) * v_blk_stride,
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(da.get(), prepacked_base->da.get(),
                                   static_cast<std::size_t>(copy_blks) * a_blk_stride,
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dks.get(), prepacked_base->dks.get(), dks.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dvs.get(), prepacked_base->dvs.get(), dvs.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dkw.get(), prepacked_base->dkw.get(), dkw.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dvw.get(), prepacked_base->dvw.get(), dvw.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        const int cut_blks = kv::seal_boundary(n_total) / k_blk;
        for (int b = sink_blks + base_seal_blks; b < cut_blks; ++b) {
            const int src_b = sink_blks + ((b - sink_blks) % base_seal_blks);
            CUDA_CHECK(cudaMemcpyAsync(dk.get() + static_cast<std::size_t>(b) * k_blk_stride,
                                       dk.get() + static_cast<std::size_t>(src_b) * k_blk_stride,
                                       k_blk_stride, cudaMemcpyDeviceToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(dv.get() + static_cast<std::size_t>(b) * v_blk_stride,
                                       dv.get() + static_cast<std::size_t>(src_b) * v_blk_stride,
                                       v_blk_stride, cudaMemcpyDeviceToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(da.get() + static_cast<std::size_t>(b) * a_blk_stride,
                                       da.get() + static_cast<std::size_t>(src_b) * a_blk_stride,
                                       a_blk_stride, cudaMemcpyDeviceToDevice, ctx.stream.get()));
        }
        ctx.sync();
    } else {
        const std::vector<float> kh =
            randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
        const std::vector<float> vh =
            randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
        const std::vector<uint16_t> k_bf16 = to_bf16(kh);
        const std::vector<uint16_t> v_bf16 = to_bf16(vh);

        if (pos0 > 0) {
            const std::size_t n0 = static_cast<std::size_t>(pos0) * k_hkv * k_d;
            DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), n0));
            DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), n0));
            pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), pos0, 0, dk.get(), dv.get(), da.get(),
                              dks.get(), dvs.get(), dkw.get(), dvw.get());
        }
        {
            const std::size_t off = static_cast<std::size_t>(pos0) * k_hkv * k_d;
            const std::size_t n1 = static_cast<std::size_t>(t_len) * k_hkv * k_d;
            DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + off, n1));
            DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + off, n1));
            pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), t_len, pos0, dk.get(), dv.get(),
                              da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
            ctx.sync();
        }
    }

    const auto hk = dk.download();
    const auto hv = dv.download();
    const auto ha = da.download();
    const auto hks = dks.download();
    const auto hvs = dvs.download();
    const auto hkw = dkw.download();
    const auto hvw = dvw.download();

    const std::vector<float> qh = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_d, 0.5);
    const std::vector<float> rel16 = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_rd, 0.4);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> proj_f = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_cols, 0.4);

    DeviceArray<uint16_t> dq(to_bf16(qh));
    DeviceArray<uint16_t> drel16(to_bf16(rel16));
    DeviceArray<uint16_t> drel_full(static_cast<std::size_t>(t_len) * k_hq * k_re);
    DeviceArray<float> drp(rel_proj);
    DeviceArray<uint16_t> dproj(to_bf16(proj_f));
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(t_len) * k_hq * k_d);

    if (!fused_rel) {
        attn::rel_logits(drel16.get(), drp.get(), t_len, drel_full.get(), ctx.stream.get());
    }
    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dk.get();
    pf.v = dv.get();
    pf.aux = da.get();
    pf.k_sink = dks.get();
    pf.v_sink = dvs.get();
    pf.k_win = dkw.get();
    pf.v_win = dvw.get();
    pf.rel_proj = fused_rel ? drp.get() : nullptr;
    pf.format = fmt;
    pf.kv_len = n_total;
    pf.tokens = t_len;
    pf.pos0 = pos0;
    pf.window = 0;
    pf.rel = fused_rel ? drel16.get() : drel_full.get();
    pf.proj = dproj.get();
    pf.proj_ld = k_cols;
    pf.out = dout.get();
    attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(dout);
    std::vector<double> ref(got.size(), 0.0);
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_all(n_total), v_all(n_total);
        for (int t = 0; t < n_total; ++t) {
            k_all[t] = read_3region_row(hk, ha, hks, hkw, fmt, false, n_total, g, t);
            v_all[t] = read_3region_row(hv, ha, hvs, hvw, fmt, true, n_total, g, t);
        }
        for (int ti = 0; ti < t_len; ++ti) {
            const int qpos = pos0 + ti;
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = qh[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d];
                }
                const auto qrot = rotate_seal_cpu(qv);
                const double sink_logit = proj_f[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(qpos + 1, -1e30);
                for (int j = 0; j <= qpos; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    const int dist = qpos - j;
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) {
                            const double r = rel16[(static_cast<std::size_t>(ti) * k_hq + hq) * k_rd + k];
                            rb += r * round_bf16_f32(rel_proj[k * k_re + dist]);
                        }
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j <= qpos; ++j) {
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj_f[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "prefill_seal %s pos0=%d len=%d fused=%d",
                  std::string(kv::name_of(fmt)).c_str(), pos0, t_len, fused_rel ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

void ref_seal_viterbi_b2(const float z[128], uint32_t out_words[8]) {
    constexpr int k_ns = 256;
    constexpr int k_pad = 12;
    float cb[1024];
    for (uint32_t w = 0; w < 1024u; ++w) cb[w] = static_cast<float>(cptc10_lut(w));

    float cur[k_ns]{};
    float nxt[k_ns]{};
    uint8_t bp_warm[k_pad][k_ns]{};
    uint8_t bp_main[128][k_ns]{};

    auto dp_step = [&](float zd, uint8_t* bp_row) {
        for (int sp = 0; sp < k_ns; ++sp) {
            const int base = (sp << 2) & 255;
            float best_c = std::numeric_limits<float>::infinity();
            uint8_t best_p = 0u;
            for (int p = 0; p < 4; ++p) {
                const float d = zd - cb[(sp << 2) | p];
                const float cand = std::fmaf(d, d, cur[base + p]);
                if (p == 0 || cand < best_c) {
                    best_c = cand;
                    best_p = static_cast<uint8_t>(p);
                }
            }
            nxt[sp] = best_c;
            if (bp_row != nullptr) bp_row[sp] = best_p;
        }
        std::memcpy(cur, nxt, sizeof(cur));
    };

    for (int s = 0; s < k_ns; ++s) cur[s] = 0.0f;
    for (int d = 128 - k_pad; d < 128; ++d) dp_step(z[d], nullptr);
    for (int d = 0; d < k_pad; ++d) dp_step(z[d], bp_warm[d]);

    float best_end = 1e30f;
    int best_s = 0;
    for (int s = 0; s < k_ns; ++s) {
        if (cur[s] < best_end) {
            best_end = cur[s];
            best_s = s;
        }
    }
    int s_init = best_s;
    for (int step = k_pad - 1; step >= 0; --step) {
        const int p = bp_warm[step][s_init];
        s_init = ((s_init << 2) | p) & 255;
    }

    for (int s = 0; s < k_ns; ++s) cur[s] = (s == s_init) ? 0.0f : 1e30f;
    for (int d = 0; d < 128; ++d) dp_step(z[d], bp_main[d]);

    for (int wi = 0; wi < 8; ++wi) out_words[wi] = 0u;
    int s = s_init;
    for (int d = 127; d >= 0; --d) {
        const uint32_t p = bp_main[d][s];
        const int bit = 2 * d;
        out_words[bit >> 5] |= (p << (bit & 31));
        s = ((s << 2) | static_cast<int>(p)) & 255;
    }
}

bool test_seal_viterbi_b2_parity(GpuContext& ctx) {
    Rng rng(0x5EA1B2C0DEC2026ULL);
    constexpr int k_vecs = 96;
    std::vector<float> h_z(static_cast<std::size_t>(k_vecs) * 128u, 0.0f);
    auto vec_ptr = [&](int v) -> float* { return h_z.data() + static_cast<std::size_t>(v) * 128u; };
    auto cb_f32 = [](uint32_t w) { return static_cast<float>(cptc10_lut(w)); };
    auto next_uni = [&]() { return static_cast<float>(rng.uniform(-1.0, 1.0)); };

    for (int d = 0; d < 128; ++d) {
        vec_ptr(0)[d] = 0.0f;
        vec_ptr(1)[d] = -0.0f;
        vec_ptr(2)[d] = 1.0f;
        vec_ptr(3)[d] = -1.0f;
    }
    for (int d = 0; d < 128; ++d) {
        const uint32_t base = static_cast<uint32_t>((d & 255) << 2);
        const float c0 = cb_f32(base | 0u);
        const float c1 = cb_f32(base | 1u);
        const float c2 = cb_f32(base | 2u);
        const float c3 = cb_f32(base | 3u);
        vec_ptr(4)[d] = 0.5f * (c0 + c1);
        vec_ptr(5)[d] = 0.5f * (c2 + c3);
        vec_ptr(6)[d] = 0.5f * (c0 + c2);
        vec_ptr(7)[d] = 0.5f * (c1 + c3);
        vec_ptr(8)[d] = cb_f32(static_cast<uint32_t>(d * 7) & 1023u);
        vec_ptr(9)[d] = (d & 1) ? c0 : -c0;
        vec_ptr(10)[d] = 0.5f * (cb_f32(0u) + cb_f32(1u));
        vec_ptr(11)[d] = 0.5f * (cb_f32(2u) + cb_f32(3u));
    }
    const float mags[8] = {1e-6f, -1e-3f, 12.0f, -100.0f, 1e4f, -1e6f, 1e11f, -1e11f};
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 128; ++d) {
            vec_ptr(12 + i)[d] = ((d % 3) == 0) ? mags[i] : (((d % 3) == 1) ? -mags[i] : 0.0f);
        }
    }
    const int bdims[8] = {0, 11, 12, 79, 80, 115, 116, 127};
    for (int i = 0; i < 8; ++i) {
        vec_ptr(20 + i)[bdims[i]] = (i & 1) ? -6.5f : 6.5f;
        vec_ptr(20 + i)[(bdims[i] + 1) & 127] = (i & 1) ? 3.25f : -3.25f;
    }
    for (int d = 0; d < 128; ++d) {
        vec_ptr(28)[d] = (d < 80) ? (next_uni() * 2.5f) : 0.0f;
        vec_ptr(29)[d] = (d >= 80) ? (next_uni() * 2.5f) : 0.0f;
        vec_ptr(30)[d] = (d >= 116 || d < 12) ? (next_uni() * 4.0f) : 0.0f;
        vec_ptr(31)[d] = (static_cast<float>(d) - 63.5f) * 0.125f;
    }
    const float scales[8] = {0.01f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 12.0f, 50.0f};
    for (int v = 32; v < k_vecs; ++v) {
        const float sc = scales[(v - 32) & 7];
        const bool gauss = ((v & 8) == 0);
        for (int d = 0; d < 128; ++d) {
            vec_ptr(v)[d] = (gauss ? static_cast<float>(rng.normal()) : next_uni()) * sc;
        }
    }

    std::vector<uint32_t> h_ref(static_cast<std::size_t>(k_vecs) * 8u, 0u);
    for (int v = 0; v < k_vecs; ++v) {
        ref_seal_viterbi_b2(vec_ptr(v), h_ref.data() + static_cast<std::size_t>(v) * 8u);
    }

    DeviceArray<float> d_z(h_z);
    DeviceArray<uint32_t> d_out80(h_ref.size());
    DeviceArray<uint32_t> d_out128(h_ref.size());
    CUDA_CHECK(cudaMemsetAsync(d_out80.get(), 0xA5, d_out80.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(d_out128.get(), 0x5A, d_out128.bytes(), ctx.stream.get()));

    seppia::test::launch_seal_viterbi_b2_80(d_z.get(), d_out80.get(), k_vecs, ctx.stream.get());
    seppia::test::launch_seal_viterbi_b2_128(d_z.get(), d_out128.get(), k_vecs, ctx.stream.get());
    ctx.sync();

    const std::vector<uint32_t> h_80 = d_out80.download();
    const std::vector<uint32_t> h_128 = d_out128.download();

    auto verify_exact = [&](const char* label, const std::vector<uint32_t>& got) -> bool {
        int bad_words = 0;
        int first_v = -1;
        int first_w = -1;
        for (int v = 0; v < k_vecs; ++v) {
            for (int w = 0; w < 8; ++w) {
                const std::size_t idx =
                    static_cast<std::size_t>(v) * 8u + static_cast<std::size_t>(w);
                if (got[idx] != h_ref[idx]) {
                    if (first_v < 0) {
                        first_v = v;
                        first_w = w;
                    }
                    ++bad_words;
                }
            }
        }
        if (bad_words == 0) {
            std::printf("PASS  %-48s vecs=%d words=%d byte_diffs=0\n", label, k_vecs, k_vecs * 8);
            return true;
        }
        const std::size_t idx =
            static_cast<std::size_t>(first_v) * 8u + static_cast<std::size_t>(first_w);
        std::printf("FAIL  %-48s bad_words=%d/%d first=(v=%d,w=%d got=0x%08x ref=0x%08x)\n",
                    label, bad_words, k_vecs * 8, first_v, first_w, got[idx], h_ref[idx]);
        return false;
    };

    bool ok = true;
    ok &= verify_exact("seal_viterbi_warp_b2<80> exact vs scalar", h_80);
    ok &= verify_exact("seal_viterbi_warp_b2<128> exact vs scalar", h_128);
    return ok;
}

bool test_seal_lut_exact(GpuContext& ctx) {
    DeviceArray<uint16_t> d_out(1024);
    seppia::test::launch_seal_lut_table(d_out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = d_out.download();
    int bad = 0;
    for (uint32_t w = 0; w < 1024u; ++w) {
        const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
        const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
        const uint32_t h = x0 + x1;
        const uint16_t exp = (h < 64u) ? k_cptc10_tab64[h]
                                       : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
        if (got[w] != exp) ++bad;
    }
    if (bad == 0) {
        std::printf("PASS  %-48s entries=1024 diffs=0\n", "read_seal_lut exact vs cptc10_f16");
        return true;
    }
    std::printf("FAIL  %-48s bad=%d/1024\n", "read_seal_lut exact vs cptc10_f16", bad);
    return false;
}

std::vector<int32_t> make_aliased_sealed_block_table(int max_pages, int phys_tokens) {
    const int sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    const int sealed_end_pages = kv::seal_boundary(phys_tokens) / attn::k_kv_page_tokens;
    const int sealed_phys_pages = sealed_end_pages - sink_pages;
    SEPPIA_TEST_CHECK(sealed_phys_pages > 0);
    std::vector<int32_t> bt(static_cast<std::size_t>(max_pages));
    for (int p = 0; p < max_pages; ++p) {
        bt[static_cast<std::size_t>(p)] = sink_pages + (p % sealed_phys_pages);
    }
    return bt;
}

bool test_seal_sparse_tight_vram_planned_scratch(GpuContext& ctx, Rng& rng, bool fast) {
    // Driver MMU page tables (~2 MiB/GiB) scale with VRAM and stay cached across large cudaFree,
    // so hold the pressure balloon outside VramScope with proportional headroom (< 1 GiB need_1h).
    cuda::DeviceBuffer vram_pressure;
    if (!fast) {
        std::size_t free_vram_bytes = 0;
        std::size_t total_vram_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram_bytes, &total_vram_bytes));
        const std::size_t leave_bytes = (std::size_t{256} << 20) + (total_vram_bytes / 256);
        if (const auto avail = cuda::try_available_vram_above_floor(0, leave_bytes);
            avail && *avail > (std::size_t{64} << 20)) {
            vram_pressure = cuda::DeviceBuffer(*avail);
        }
    }
    VramScope vram;
    bool ok = true;
    {
        const attn::GqaShape k_shape =
            fast ? attn::GqaShape{2, 1, 256} : attn::GqaShape{16, 2, 256};
        const int phys_pages = fast ? 25 : 256;
        const int phys_tokens = phys_pages * attn::k_kv_page_tokens;
        constexpr int k_cr = 4;
        const int top_blocks = fast ? 32 : 512;
        const int budget = top_blocks * k_cr;
        const int q_tokens = fast ? 16 : 64;
        const int kv_len = fast ? 16640 : 1048576;
        const int pos0 = kv_len - q_tokens;
        const int max_pages = kv_len / attn::k_kv_page_tokens;
        const int n_pool_blocks = pos0 / k_cr;

        DeviceArray<int32_t> d_bt(make_aliased_sealed_block_table(max_pages, phys_tokens));

        const std::vector<float> kh =
            randn_bf16(rng, static_cast<std::size_t>(phys_tokens) * k_shape.kv_heads * k_shape.head_dim, 0.4);
        const std::vector<float> vh =
            randn_bf16(rng, static_cast<std::size_t>(phys_tokens) * k_shape.kv_heads * k_shape.head_dim, 0.4);
        const std::vector<float> qh =
            randn_bf16(rng, static_cast<std::size_t>(q_tokens) * k_shape.q_heads * k_shape.head_dim, 0.4);
        DeviceArray<uint16_t> d_k_in(to_bf16(kh));
        DeviceArray<uint16_t> d_v_in(to_bf16(vh));
        DeviceArray<uint16_t> d_q(to_bf16(qh));

        std::vector<int32_t> h_sel(static_cast<std::size_t>(q_tokens) * top_blocks);
        const int stride = std::max(1, n_pool_blocks / (top_blocks + 32));
        for (int q_i = 0; q_i < q_tokens; ++q_i) {
            const int base = (q_i * 7) % stride;
            for (int b = 0; b < top_blocks; ++b) {
                const int blk = std::min(n_pool_blocks - 1, base + b * stride);
                h_sel[static_cast<std::size_t>(q_i) * top_blocks + b] = blk;
            }
        }
        DeviceArray<int32_t> d_sel(h_sel);

        for (kv::Format fmt :
             {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            const std::size_t k_bytes =
                attn::gqa_k_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim);
            const std::size_t v_bytes =
                attn::gqa_v_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim);
            const std::size_t a_bytes =
                attn::gqa_aux_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim);
            DeviceArray<uint8_t> dk(k_bytes);
            DeviceArray<uint8_t> dv(v_bytes);
            DeviceArray<uint8_t> da(a_bytes);
            DeviceArray<uint16_t> dks(attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dvs(attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dkw(attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dvw(attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);

            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = d_k_in.get();
            pk.v = d_v_in.get();
            pk.tokens = phys_tokens;
            pk.pos0 = 0;
            pk.k_cache = dk.get();
            pk.v_cache = dv.get();
            pk.aux_cache = da.get();
            pk.k_sink = dks.get();
            pk.v_sink = dvs.get();
            pk.k_win = dkw.get();
            pk.v_win = dvw.get();
            pk.shape = k_shape;
            attn::gqa_pack_kv(pk, ctx.stream.get());

            const std::size_t ws_bytes = attn::gqa_prefill_scratch_bytes(fmt, kv_len, k_shape);
            SEPPIA_TEST_CHECK(ws_bytes > 0);
            DeviceArray<uint8_t> d_ws(ws_bytes);
            DeviceArray<uint16_t> d_out_planned(
                static_cast<std::size_t>(q_tokens) * k_shape.q_heads * k_shape.head_dim);
            DeviceArray<uint16_t> d_out_tight(d_out_planned.count());
            DeviceArray<uint16_t> d_out_inline(d_out_planned.count());

            attn::GqaPrefill pf{};
            pf.q = d_q.get();
            pf.format = fmt;
            pf.k_cache = dk.get();
            pf.v_cache = dv.get();
            pf.aux_cache = da.get();
            pf.k_sink = dks.get();
            pf.v_sink = dvs.get();
            pf.k_win = dkw.get();
            pf.v_win = dvw.get();
            pf.tokens = q_tokens;
            pf.pos0 = pos0;
            pf.kv_len = kv_len;
            pf.selected_blocks = d_sel.get();
            pf.top_blocks = top_blocks;
            pf.compress_ratio = k_cr;
            pf.budget_tokens = budget;
            pf.shape = k_shape;
            pf.block_table = d_bt.get();
            pf.max_pages = max_pages;

            auto run_planned = [&](std::size_t scratch_b, uint16_t* out_ptr) {
                perf::RequestScope req_scope;
                pf.scratch = d_ws.get();
                pf.scratch_bytes = scratch_b;
                pf.out = out_ptr;
                attn::gqa_prefill(pf, ctx.stream.get());
                ctx.sync();
                int fallback_hits = 0;
                for (int i = 0; i < req_scope.note_count; ++i) {
                    if (req_scope.notes[static_cast<std::size_t>(i)].tag == "seal_unpack_fallback") {
                        ++fallback_hits;
                    }
                }
                SEPPIA_TEST_EQ(fallback_hits, 0);
            };

            run_planned(ws_bytes, d_out_planned.get());
            constexpr std::size_t k_path_b_bytes = std::size_t{8} << 20;
            const std::size_t tight_bytes = std::min(ws_bytes, k_path_b_bytes);
            run_planned(tight_bytes, d_out_tight.get());

            {
                perf::RequestScope inline_scope;
                pf.scratch = nullptr;
                pf.scratch_bytes = 0;
                pf.out = d_out_inline.get();
                attn::gqa_prefill(pf, ctx.stream.get());
                ctx.sync();
            }

            const auto got_a = bf16_download(d_out_planned);
            const auto got_b = bf16_download(d_out_tight);
            const auto ref_f32 = bf16_download(d_out_inline);
            const auto ref = to_f64(ref_f32);
            const double rl2_a = rel_l2(got_a, ref);
            const double mabs_a = max_abs(got_a, ref);
            const double rl2_b = rel_l2(got_b, ref);
            const double mabs_b = max_abs(got_b, ref);
            const bool pass =
                (rl2_a < 1e-2 && mabs_a < 2e-2 && rl2_b < 1e-2 && mabs_b < 2e-2);
            std::printf(
                "%s seal_sparse_planned %s kv_len=%d ws=%.1fMiB/%.1fMiB "
                "rel_l2=%.5f/%.5f max_abs=%.5f/%.5f\n",
                pass ? "PASS" : "FAIL", std::string(kv::name_of(fmt)).c_str(), kv_len,
                static_cast<double>(ws_bytes) / (1024.0 * 1024.0),
                static_cast<double>(tight_bytes) / (1024.0 * 1024.0), rl2_a, rl2_b, mabs_a, mabs_b);
            ok &= pass;
        }
    }
    if (!fast) vram.check_clean("seal_sparse_tight_vram_planned_scratch");
    return ok;
}

bool test_seal_dense_strip_unpack_over_16k(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    bool ok = true;
    {
        const int phys_pages = fast ? 25 : 256;
        const int phys_tokens = phys_pages * attn::k_kv_page_tokens;
        const int kv_len = fast ? 16640 : 32768;
        const int q_tokens = fast ? 16 : 256;
        const int pos0 = kv_len - q_tokens;
        const int max_pages = kv_len / attn::k_kv_page_tokens;

        DeviceArray<int32_t> d_bt(make_aliased_sealed_block_table(max_pages, phys_tokens));

        const std::array<attn::GqaShape, 2> shapes =
            fast ? std::array<attn::GqaShape, 2>{attn::GqaShape{2, 1, 256},
                                                 attn::GqaShape{2, 1, 128}}
                 : std::array<attn::GqaShape, 2>{attn::GqaShape{16, 2, 256},
                                                 attn::GqaShape{16, 4, 128}};
        for (const attn::GqaShape shape : shapes) {
            const std::vector<float> kh = randn_bf16(
                rng, static_cast<std::size_t>(phys_tokens) * shape.kv_heads * shape.head_dim, 0.4);
            const std::vector<float> vh = randn_bf16(
                rng, static_cast<std::size_t>(phys_tokens) * shape.kv_heads * shape.head_dim, 0.4);
            const std::vector<float> qh = randn_bf16(
                rng, static_cast<std::size_t>(q_tokens) * shape.q_heads * shape.head_dim, 0.4);
            DeviceArray<uint16_t> d_k_in(to_bf16(kh));
            DeviceArray<uint16_t> d_v_in(to_bf16(vh));
            DeviceArray<uint16_t> d_q(to_bf16(qh));

            for (kv::Format fmt :
                 {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
                DeviceArray<uint8_t> dk(attn::gqa_k_bytes(fmt, phys_tokens, shape.kv_heads, shape.head_dim));
                DeviceArray<uint8_t> dv(attn::gqa_v_bytes(fmt, phys_tokens, shape.kv_heads, shape.head_dim));
                DeviceArray<uint8_t> da(attn::gqa_aux_bytes(fmt, phys_tokens, shape.kv_heads, shape.head_dim));
                DeviceArray<uint16_t> dks(attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2);
                DeviceArray<uint16_t> dvs(attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2);
                DeviceArray<uint16_t> dkw(attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2);
                DeviceArray<uint16_t> dvw(attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2);

                attn::GqaPackKv pk{};
                pk.format = fmt;
                pk.k = d_k_in.get();
                pk.v = d_v_in.get();
                pk.tokens = phys_tokens;
                pk.pos0 = 0;
                pk.k_cache = dk.get();
                pk.v_cache = dv.get();
                pk.aux_cache = da.get();
                pk.k_sink = dks.get();
                pk.v_sink = dvs.get();
                pk.k_win = dkw.get();
                pk.v_win = dvw.get();
                pk.shape = shape;
                attn::gqa_pack_kv(pk, ctx.stream.get());

                const std::size_t ws_bytes = attn::gqa_prefill_scratch_bytes(fmt, kv_len, shape);
                SEPPIA_TEST_CHECK(ws_bytes > 0);
                DeviceArray<uint8_t> d_ws(ws_bytes);
                DeviceArray<uint16_t> d_out_strip(
                    static_cast<std::size_t>(q_tokens) * shape.q_heads * shape.head_dim);
                DeviceArray<uint16_t> d_out_inline(d_out_strip.count());

                attn::GqaPrefill pf{};
                pf.q = d_q.get();
                pf.format = fmt;
                pf.k_cache = dk.get();
                pf.v_cache = dv.get();
                pf.aux_cache = da.get();
                pf.k_sink = dks.get();
                pf.v_sink = dvs.get();
                pf.k_win = dkw.get();
                pf.v_win = dvw.get();
                pf.tokens = q_tokens;
                pf.pos0 = pos0;
                pf.kv_len = kv_len;
                pf.shape = shape;
                pf.block_table = d_bt.get();
                pf.max_pages = max_pages;

                {
                    perf::RequestScope req_scope;
                    pf.scratch = d_ws.get();
                    pf.scratch_bytes = ws_bytes;
                    pf.out = d_out_strip.get();
                    attn::gqa_prefill(pf, ctx.stream.get());
                    ctx.sync();
                    int fallback_hits = 0;
                    for (int i = 0; i < req_scope.note_count; ++i) {
                        if (req_scope.notes[static_cast<std::size_t>(i)].tag == "seal_unpack_fallback") {
                            ++fallback_hits;
                        }
                    }
                    SEPPIA_TEST_EQ(fallback_hits, 0);
                }

                {
                    perf::RequestScope inline_scope;
                    pf.scratch = nullptr;
                    pf.scratch_bytes = 0;
                    pf.out = d_out_inline.get();
                    attn::gqa_prefill(pf, ctx.stream.get());
                    ctx.sync();
                }

                const auto got = bf16_download(d_out_strip);
                const auto ref_f32 = bf16_download(d_out_inline);
                const auto ref = to_f64(ref_f32);
                const double rl2 = rel_l2(got, ref);
                const double mabs = max_abs(got, ref);
                const bool pass = (rl2 < 1e-2 && mabs < 2e-2);
                std::printf(
                    "%s seal_dense_strip %s hd=%d kv_len=%d ws=%.1fMiB rel_l2=%.5f max_abs=%.5f\n",
                    pass ? "PASS" : "FAIL", std::string(kv::name_of(fmt)).c_str(), shape.head_dim,
                    kv_len, static_cast<double>(ws_bytes) / (1024.0 * 1024.0), rl2, mabs);
                ok &= pass;
            }
        }
    }
    if (!fast) vram.check_clean("seal_dense_strip_unpack_over_16k");
    return ok;
}

bool test_seal_heavy_tailed_outliers_and_multichunk(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    bool ok = true;
    {
        const attn::GqaShape shape = fast ? attn::GqaShape{2, 1, 256} : attn::GqaShape{16, 2, 256};
        const int kv_len = fast ? 400 : 8192;
        const int q_tail = fast ? 16 : 64;
        const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
        const std::array<int, 4> needles =
            fast ? std::array<int, 4>{37, 135, 250, 399} : std::array<int, 4>{37, 1029, 3911, 4095};
        const std::array<int, 4> needle_channels = {19, 83, 147, 211};

        auto sample_student_t3 = [&]() -> float {
            const double z = rng.normal();
            const double g0 = rng.normal();
            const double g1 = rng.normal();
            const double g2 = rng.normal();
            const double chi2 = std::max(0.05, g0 * g0 + g1 * g1 + g2 * g2);
            const double t = z / std::sqrt(chi2 / 3.0);
            return static_cast<float>(std::clamp(t * 0.25, -8.0, 8.0));
        };

        std::vector<float> h_k(static_cast<std::size_t>(kv_len) * shape.kv_heads * shape.head_dim);
        std::vector<float> h_v(static_cast<std::size_t>(kv_len) * shape.kv_heads * shape.head_dim);
        for (int t = 0; t < kv_len; ++t) {
            const float sink_boost = (t < 4) ? 50.0f : 1.0f;
            for (int g = 0; g < shape.kv_heads; ++g) {
                for (int d = 0; d < shape.head_dim; ++d) {
                    const float ch_boost = (d == 5 || d == 71 || d == 139 || d == 203) ? 6.0f : 1.0f;
                    const std::size_t idx =
                        (static_cast<std::size_t>(t) * shape.kv_heads + g) * shape.head_dim + d;
                    h_k[idx] = round_bf16_f32(
                        std::clamp(sample_student_t3() * sink_boost * ch_boost, -60.0f, 60.0f));
                    h_v[idx] = round_bf16_f32(std::clamp(sample_student_t3() * ch_boost, -30.0f, 30.0f));
                }
            }
        }

        std::vector<std::vector<float>> needle_keys(needles.size(), std::vector<float>(shape.head_dim));
        for (std::size_t ni = 0; ni < needles.size(); ++ni) {
            const int pos = needles[ni];
            const int sig_ch = needle_channels[ni];
            const int k_block = static_cast<int>(ni) * 64;
            for (int d = 0; d < shape.head_dim; ++d) {
                const bool in_blk = (d >= k_block && d < k_block + 64);
                const float kv = in_blk ? (((d & 1) == 0) ? 1.0f : -1.0f) : 0.0f;
                needle_keys[ni][d] = kv;
            }
            for (int g = 0; g < shape.kv_heads; ++g) {
                for (int d = 0; d < shape.head_dim; ++d) {
                    const std::size_t idx =
                        (static_cast<std::size_t>(pos) * shape.kv_heads + g) * shape.head_dim + d;
                    h_k[idx] = round_bf16_f32(needle_keys[ni][d] * 8.0f);
                    h_v[idx] = (d == sig_ch) ? 12.0f : 0.0f;
                }
            }
        }

        std::vector<float> h_q_needles(
            static_cast<std::size_t>(needles.size()) * shape.q_heads * shape.head_dim, 0.0f);
        for (std::size_t ni = 0; ni < needles.size(); ++ni) {
            for (int hq = 0; hq < shape.q_heads; ++hq) {
                for (int d = 0; d < shape.head_dim; ++d) {
                    h_q_needles[(ni * shape.q_heads + hq) * shape.head_dim + d] =
                        round_bf16_f32(needle_keys[ni][d] * 3.0f);
                }
            }
        }
        const std::vector<float> h_q_tail = randn_bf16(
            rng, static_cast<std::size_t>(q_tail) * shape.q_heads * shape.head_dim, 0.35);

        DeviceArray<uint16_t> d_k_in(to_bf16(h_k));
        DeviceArray<uint16_t> d_v_in(to_bf16(h_v));
        DeviceArray<uint16_t> d_q_needles(to_bf16(h_q_needles));
        DeviceArray<uint16_t> d_q_tail(to_bf16(h_q_tail));

        for (kv::Format fmt :
             {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            auto pack_with_chunk = [&](int chunk, DeviceArray<uint8_t>& dk, DeviceArray<uint8_t>& dv,
                                       DeviceArray<uint8_t>& da, DeviceArray<uint16_t>& dks,
                                       DeviceArray<uint16_t>& dvs, DeviceArray<uint16_t>& dkw,
                                       DeviceArray<uint16_t>& dvw) {
                for (int p0 = 0; p0 < kv_len; p0 += chunk) {
                    const int len = std::min(chunk, kv_len - p0);
                    const std::size_t elem_off =
                        static_cast<std::size_t>(p0) * shape.kv_heads * shape.head_dim;
                    attn::GqaPackKv pk{};
                    pk.format = fmt;
                    pk.k = d_k_in.get() + elem_off;
                    pk.v = d_v_in.get() + elem_off;
                    pk.tokens = len;
                    pk.pos0 = p0;
                    pk.k_cache = dk.get();
                    pk.v_cache = dv.get();
                    pk.aux_cache = da.get();
                    pk.k_sink = dks.get();
                    pk.v_sink = dvs.get();
                    pk.k_win = dkw.get();
                    pk.v_win = dvw.get();
                    pk.shape = shape;
                    attn::gqa_pack_kv(pk, ctx.stream.get());
                }
            };

            const std::size_t kb = attn::gqa_k_bytes(fmt, kv_len, shape.kv_heads, shape.head_dim);
            const std::size_t vb = attn::gqa_v_bytes(fmt, kv_len, shape.kv_heads, shape.head_dim);
            const std::size_t ab = attn::gqa_aux_bytes(fmt, kv_len, shape.kv_heads, shape.head_dim);
            const std::size_t sb = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2;
            const std::size_t wb = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2;

            DeviceArray<uint8_t> dk_one(kb), dv_one(vb), da_one(ab);
            DeviceArray<uint16_t> dks_one(sb), dvs_one(sb), dkw_one(wb), dvw_one(wb);
            pack_with_chunk(kv_len, dk_one, dv_one, da_one, dks_one, dvs_one, dkw_one, dvw_one);

            const std::size_t pre_ws_bytes =
                std::max<std::size_t>(attn::gqa_prefill_scratch_bytes(fmt, kv_len, shape), 256u);
            DeviceArray<uint8_t> d_pre_ws(pre_ws_bytes);
            DeviceArray<uint16_t> d_out_one(
                static_cast<std::size_t>(q_tail) * shape.q_heads * shape.head_dim);

            auto run_tail_prefill = [&](const DeviceArray<uint8_t>& dk,
                                        const DeviceArray<uint8_t>& dv,
                                        const DeviceArray<uint8_t>& da,
                                        const DeviceArray<uint16_t>& dks,
                                        const DeviceArray<uint16_t>& dvs,
                                        const DeviceArray<uint16_t>& dkw,
                                        const DeviceArray<uint16_t>& dvw,
                                        DeviceArray<uint16_t>& d_out) {
                attn::GqaPrefill pf{};
                pf.q = d_q_tail.get();
                pf.format = fmt;
                pf.k_cache = dk.get();
                pf.v_cache = dv.get();
                pf.aux_cache = da.get();
                pf.k_sink = dks.get();
                pf.v_sink = dvs.get();
                pf.k_win = dkw.get();
                pf.v_win = dvw.get();
                pf.tokens = q_tail;
                pf.pos0 = kv_len - q_tail;
                pf.kv_len = kv_len;
                pf.scale = scale;
                pf.scratch = d_pre_ws.get();
                pf.scratch_bytes = pre_ws_bytes;
                pf.out = d_out.get();
                pf.shape = shape;
                attn::gqa_prefill(pf, ctx.stream.get());
                ctx.sync();
            };

            run_tail_prefill(dk_one, dv_one, da_one, dks_one, dvs_one, dkw_one, dvw_one, d_out_one);
            const auto out_one_f = bf16_download(d_out_one);
            const auto out_one_d = to_f64(out_one_f);

            const std::vector<int> chunks =
                fast ? std::vector<int>{176} : std::vector<int>{512, 2048, 500};
            for (const int chunk : chunks) {
                DeviceArray<uint8_t> dk_c(kb), dv_c(vb), da_c(ab);
                DeviceArray<uint16_t> dks_c(sb), dvs_c(sb), dkw_c(wb), dvw_c(wb);
                pack_with_chunk(chunk, dk_c, dv_c, da_c, dks_c, dvs_c, dkw_c, dvw_c);
                DeviceArray<uint16_t> d_out_c(d_out_one.count());
                run_tail_prefill(dk_c, dv_c, da_c, dks_c, dvs_c, dkw_c, dvw_c, d_out_c);
                const auto got_c = bf16_download(d_out_c);
                const double rl2 = rel_l2(got_c, out_one_d);
                const double mabs = max_abs(got_c, out_one_d);
                const bool c_ok = (std::isfinite(rl2) && rl2 < 1e-3 && mabs < 2e-2);
                ok &= c_ok;
                if (!c_ok) {
                    std::printf(
                        "FAIL seal_multichunk %s kv_len=%d chunk=%d rel_l2=%.6f max_abs=%.6f\n",
                        kv::name_of(fmt).data(), kv_len, chunk, rl2, mabs);
                }
            }

            const std::size_t dec_ws_bytes = attn::gqa_decode_scratch_bytes(4, shape);
            DeviceArray<uint8_t> d_dec_ws(dec_ws_bytes);
            int needle_hits = 0;
            for (std::size_t ni = 0; ni < needles.size(); ++ni) {
                DeviceArray<uint16_t> d_out_a(static_cast<std::size_t>(shape.q_heads * shape.head_dim));
                DeviceArray<uint16_t> d_out_b(static_cast<std::size_t>(shape.q_heads * shape.head_dim));
                attn::GqaDecode dec{};
                dec.q = d_q_needles.get() + ni * shape.q_heads * shape.head_dim;
                dec.m = 1;
                dec.format = fmt;
                dec.k_cache = dk_one.get();
                dec.v_cache = dv_one.get();
                dec.aux_cache = da_one.get();
                dec.k_sink = dks_one.get();
                dec.v_sink = dvs_one.get();
                dec.k_win = dkw_one.get();
                dec.v_win = dvw_one.get();
                dec.pos0 = kv_len - 1;
                dec.max_ctx_tokens = kv_len;
                dec.scale = scale;
                dec.scratch = d_dec_ws.get();
                dec.scratch_bytes = dec_ws_bytes;
                dec.shape = shape;
                dec.sms = 128;

                dec.out = d_out_a.get();
                attn::gqa_decode(dec, ctx.stream.get());
                const bool check_det = !fast || (ni == 1u);
                if (check_det) {
                    dec.out = d_out_b.get();
                    attn::gqa_decode(dec, ctx.stream.get());
                }
                ctx.sync();

                if (check_det) {
                    const auto raw_a = d_out_a.download();
                    const auto raw_b = d_out_b.download();
                    ok &= (std::memcmp(raw_a.data(), raw_b.data(), raw_a.size() * 2) == 0);
                }

                const auto out_f = bf16_download(d_out_a);
                bool all_heads_hit = true;
                for (int hq = 0; hq < shape.q_heads; ++hq) {
                    int best_d = 0;
                    float best_v = -1e30f;
                    for (int d = 0; d < shape.head_dim; ++d) {
                        const float v = out_f[static_cast<std::size_t>(hq * shape.head_dim + d)];
                        if (v > best_v) {
                            best_v = v;
                            best_d = d;
                        }
                    }
                    if (best_d != needle_channels[ni]) all_heads_hit = false;
                }
                if (all_heads_hit) ++needle_hits;
            }

            bool batch_det_ok = true;
            for (const int m_w : {2, 4}) {
                DeviceArray<uint16_t> d_ma(
                    static_cast<std::size_t>(m_w * shape.q_heads * shape.head_dim));
                DeviceArray<uint16_t> d_mb(d_ma.count());
                attn::GqaDecode dec{};
                dec.q = d_q_needles.get();
                dec.m = m_w;
                dec.format = fmt;
                dec.k_cache = dk_one.get();
                dec.v_cache = dv_one.get();
                dec.aux_cache = da_one.get();
                dec.k_sink = dks_one.get();
                dec.v_sink = dvs_one.get();
                dec.k_win = dkw_one.get();
                dec.v_win = dvw_one.get();
                dec.pos0 = kv_len - m_w;
                dec.max_ctx_tokens = kv_len;
                dec.scale = scale;
                dec.scratch = d_dec_ws.get();
                dec.scratch_bytes = dec_ws_bytes;
                dec.shape = shape;
                dec.sms = 128;

                dec.out = d_ma.get();
                attn::gqa_decode(dec, ctx.stream.get());
                dec.out = d_mb.get();
                attn::gqa_decode(dec, ctx.stream.get());
                ctx.sync();
                const auto ra = d_ma.download();
                const auto rb = d_mb.download();
                batch_det_ok &= (std::memcmp(ra.data(), rb.data(), ra.size() * 2) == 0);
            }

            const bool fmt_ok = (needle_hits == static_cast<int>(needles.size())) && batch_det_ok;
            ok &= fmt_ok;
            std::printf("%s seal_heavy_tail_multichunk %s kv_len=%d needles=%d/%zu det=%d\n",
                        fmt_ok ? "PASS" : "FAIL", kv::name_of(fmt).data(), kv_len, needle_hits,
                        needles.size(), batch_det_ok ? 1 : 0);
        }

        if (fast) {
            constexpr int k_strip_kv = 16640;
            constexpr int k_strip_q = 16;
            constexpr int k_base_pages = 25;
            constexpr int k_base_tokens = 352;
            constexpr int k_split_start = 16560;
            constexpr int k_tail_start_page = kv::seal_pack_block_begin(k_split_start);
            constexpr int k_split_tokens = k_strip_kv - k_split_start;
            constexpr int k_max_pages = k_strip_kv / attn::k_kv_page_tokens;
            constexpr int k_tail_pages = k_max_pages - k_tail_start_page;
            constexpr int k_phys_pages = k_base_pages + k_tail_pages;

            std::vector<int32_t> h_bt =
                make_aliased_sealed_block_table(k_max_pages, k_base_pages * attn::k_kv_page_tokens);
            for (int p = 0; p < k_tail_pages; ++p) {
                h_bt[static_cast<std::size_t>(k_tail_start_page + p)] = k_base_pages + p;
            }
            DeviceArray<int32_t> d_bt(h_bt);

            std::vector<float> h_ks(
                static_cast<std::size_t>(k_split_tokens) * shape.kv_heads * shape.head_dim);
            std::vector<float> h_vs(h_ks.size());
            for (int t = 0; t < k_split_tokens; ++t) {
                for (int g = 0; g < shape.kv_heads; ++g) {
                    for (int d = 0; d < shape.head_dim; ++d) {
                        const std::size_t idx =
                            (static_cast<std::size_t>(t) * shape.kv_heads + g) * shape.head_dim + d;
                        h_ks[idx] = round_bf16_f32(std::clamp(sample_student_t3(), -60.0f, 60.0f));
                        h_vs[idx] = round_bf16_f32(std::clamp(sample_student_t3(), -30.0f, 30.0f));
                    }
                }
            }
            DeviceArray<uint16_t> d_ks_in(to_bf16(h_ks));
            DeviceArray<uint16_t> d_vs_in(to_bf16(h_vs));
            const std::size_t win_elems =
                attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2;
            const std::vector<uint16_t> h_win_k = to_bf16(randn_bf16(rng, win_elems, 0.4));
            const std::vector<uint16_t> h_win_v = to_bf16(randn_bf16(rng, win_elems, 0.4));

            for (kv::Format fmt : {kv::Format::seal42, kv::Format::seal2}) {
                const std::size_t k_pb =
                    attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
                const std::size_t v_pb =
                    attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
                const std::size_t a_pb =
                    attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
                const std::size_t sb = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2;
                const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, k_strip_kv, shape);
                DeviceArray<uint8_t> d_ws(ws_b);

                DeviceArray<uint8_t> dk0(k_phys_pages * k_pb), dv0(k_phys_pages * v_pb),
                    da0(k_phys_pages * a_pb);
                DeviceArray<uint16_t> dks0(sb), dvs0(sb), dkw0(win_elems), dvw0(win_elems);
                dk0.zero(ctx.stream.get());
                dv0.zero(ctx.stream.get());
                da0.zero(ctx.stream.get());
                dks0.zero(ctx.stream.get());
                dvs0.zero(ctx.stream.get());
                auto pack_into = [&](int p0, int len, const uint16_t* k_src,
                                     const uint16_t* v_src, DeviceArray<uint8_t>& dk,
                                     DeviceArray<uint8_t>& dv, DeviceArray<uint8_t>& da,
                                     DeviceArray<uint16_t>& dks, DeviceArray<uint16_t>& dvs,
                                     DeviceArray<uint16_t>& dkw, DeviceArray<uint16_t>& dvw) {
                    attn::GqaPackKvPaged pk{};
                    pk.format = fmt;
                    pk.k = k_src;
                    pk.v = v_src;
                    pk.tokens = len;
                    pk.pos0 = p0;
                    pk.block_table = d_bt.get();
                    pk.max_pages = k_max_pages;
                    pk.k_cache = dk.get();
                    pk.v_cache = dv.get();
                    pk.aux_cache = da.get();
                    pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                    pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                    pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                    pk.k_sink = dks.get();
                    pk.v_sink = dvs.get();
                    pk.k_win = dkw.get();
                    pk.v_win = dvw.get();
                    pk.shape = shape;
                    attn::gqa_pack_kv_paged(pk, ctx.stream.get());
                };
                pack_into(0, k_base_tokens, d_k_in.get(), d_v_in.get(), dk0, dv0, da0, dks0, dvs0,
                          dkw0, dvw0);
                dkw0.upload(h_win_k);
                dvw0.upload(h_win_v);

                auto run_strip_pack_prefill = [&](int chunk) -> std::vector<float> {
                    DeviceArray<uint8_t> dk(k_phys_pages * k_pb), dv(k_phys_pages * v_pb),
                        da(k_phys_pages * a_pb);
                    DeviceArray<uint16_t> dks(sb), dvs(sb), dkw(win_elems), dvw(win_elems);
                    CUDA_CHECK(cudaMemcpyAsync(dk.get(), dk0.get(), dk.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dv.get(), dv0.get(), dv.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(da.get(), da0.get(), da.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dks.get(), dks0.get(), dks.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dvs.get(), dvs0.get(), dvs.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dkw.get(), dkw0.get(), dkw.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dvw.get(), dvw0.get(), dvw.bytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    for (int p0 = k_split_start; p0 < k_strip_kv; p0 += chunk) {
                        const int len = std::min(chunk, k_strip_kv - p0);
                        const std::size_t off =
                            static_cast<std::size_t>(p0 - k_split_start) * shape.kv_heads *
                            shape.head_dim;
                        pack_into(p0, len, d_ks_in.get() + off, d_vs_in.get() + off, dk, dv, da,
                                  dks, dvs, dkw, dvw);
                    }
                    DeviceArray<uint16_t> d_out(
                        static_cast<std::size_t>(k_strip_q) * shape.q_heads * shape.head_dim);
                    attn::GqaPrefill pf{};
                    pf.q = d_q_tail.get();
                    pf.format = fmt;
                    pf.k_cache = dk.get();
                    pf.v_cache = dv.get();
                    pf.aux_cache = da.get();
                    pf.k_sink = dks.get();
                    pf.v_sink = dvs.get();
                    pf.k_win = dkw.get();
                    pf.v_win = dvw.get();
                    pf.tokens = k_strip_q;
                    pf.pos0 = k_strip_kv - k_strip_q;
                    pf.kv_len = k_strip_kv;
                    pf.scale = scale;
                    pf.scratch = d_ws.get();
                    pf.scratch_bytes = ws_b;
                    pf.block_table = d_bt.get();
                    pf.max_pages = k_max_pages;
                    pf.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                    pf.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                    pf.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                    pf.out = d_out.get();
                    pf.shape = shape;
                    attn::gqa_prefill(pf, ctx.stream.get());
                    ctx.sync();
                    return bf16_download(d_out);
                };

                const auto ref_f = run_strip_pack_prefill(48);
                const auto got_split = run_strip_pack_prefill(16);
                const auto ref_d = to_f64(ref_f);
                const double rl2 = rel_l2(got_split, ref_d);
                const double mabs = max_abs(got_split, ref_d);
                const bool s_ok = (std::isfinite(rl2) && rl2 < 1e-3 && mabs < 2e-2);
                ok &= s_ok;
                std::printf("%s seal_4k_16k_boundary %s kv_len=%d rel_l2=%.6f max_abs=%.6f\n",
                            s_ok ? "PASS" : "FAIL", kv::name_of(fmt).data(), k_strip_kv, rl2, mabs);
            }
        } else {
            constexpr int k_strip_kv = 20480;
            constexpr int k_strip_q = 64;
            std::vector<float> h_ks(
                static_cast<std::size_t>(k_strip_kv) * shape.kv_heads * shape.head_dim);
            std::vector<float> h_vs(h_ks.size());
            for (int t = 0; t < k_strip_kv; ++t) {
                const float sink_boost = (t < 4) ? 50.0f : 1.0f;
                for (int g = 0; g < shape.kv_heads; ++g) {
                    for (int d = 0; d < shape.head_dim; ++d) {
                        const std::size_t idx =
                            (static_cast<std::size_t>(t) * shape.kv_heads + g) * shape.head_dim + d;
                        h_ks[idx] = round_bf16_f32(
                            std::clamp(sample_student_t3() * sink_boost, -60.0f, 60.0f));
                        h_vs[idx] = round_bf16_f32(std::clamp(sample_student_t3(), -30.0f, 30.0f));
                    }
                }
            }
            DeviceArray<uint16_t> d_ks_in(to_bf16(h_ks));
            DeviceArray<uint16_t> d_vs_in(to_bf16(h_vs));
            for (kv::Format fmt : {kv::Format::seal42, kv::Format::seal2}) {
                const std::size_t kb =
                    attn::gqa_k_bytes(fmt, k_strip_kv, shape.kv_heads, shape.head_dim);
                const std::size_t vb =
                    attn::gqa_v_bytes(fmt, k_strip_kv, shape.kv_heads, shape.head_dim);
                const std::size_t ab =
                    attn::gqa_aux_bytes(fmt, k_strip_kv, shape.kv_heads, shape.head_dim);
                const std::size_t sb = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2;
                const std::size_t wb = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2;
                const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, k_strip_kv, shape);
                DeviceArray<uint8_t> d_ws(ws_b);

                auto run_strip_pack_prefill = [&](int chunk) -> std::vector<float> {
                    DeviceArray<uint8_t> dk(kb), dv(vb), da(ab);
                    DeviceArray<uint16_t> dks(sb), dvs(sb), dkw(wb), dvw(wb);
                    for (int p0 = 0; p0 < k_strip_kv; p0 += chunk) {
                        const int len = std::min(chunk, k_strip_kv - p0);
                        const std::size_t off =
                            static_cast<std::size_t>(p0) * shape.kv_heads * shape.head_dim;
                        attn::GqaPackKv pk{};
                        pk.format = fmt;
                        pk.k = d_ks_in.get() + off;
                        pk.v = d_vs_in.get() + off;
                        pk.tokens = len;
                        pk.pos0 = p0;
                        pk.k_cache = dk.get();
                        pk.v_cache = dv.get();
                        pk.aux_cache = da.get();
                        pk.k_sink = dks.get();
                        pk.v_sink = dvs.get();
                        pk.k_win = dkw.get();
                        pk.v_win = dvw.get();
                        pk.shape = shape;
                        attn::gqa_pack_kv(pk, ctx.stream.get());
                    }
                    DeviceArray<uint16_t> d_out(
                        static_cast<std::size_t>(k_strip_q) * shape.q_heads * shape.head_dim);
                    attn::GqaPrefill pf{};
                    pf.q = d_q_tail.get();
                    pf.format = fmt;
                    pf.k_cache = dk.get();
                    pf.v_cache = dv.get();
                    pf.aux_cache = da.get();
                    pf.k_sink = dks.get();
                    pf.v_sink = dvs.get();
                    pf.k_win = dkw.get();
                    pf.v_win = dvw.get();
                    pf.tokens = k_strip_q;
                    pf.pos0 = k_strip_kv - k_strip_q;
                    pf.kv_len = k_strip_kv;
                    pf.scale = scale;
                    pf.scratch = d_ws.get();
                    pf.scratch_bytes = ws_b;
                    pf.out = d_out.get();
                    pf.shape = shape;
                    attn::gqa_prefill(pf, ctx.stream.get());
                    ctx.sync();
                    return bf16_download(d_out);
                };

                const auto ref_f = run_strip_pack_prefill(k_strip_kv);
                const auto got_4k = run_strip_pack_prefill(4096);
                const auto ref_d = to_f64(ref_f);
                const double rl2 = rel_l2(got_4k, ref_d);
                const double mabs = max_abs(got_4k, ref_d);
                const bool s_ok = (std::isfinite(rl2) && rl2 < 1e-3 && mabs < 2e-2);
                ok &= s_ok;
                std::printf("%s seal_4k_16k_boundary %s kv_len=%d rel_l2=%.6f max_abs=%.6f\n",
                            s_ok ? "PASS" : "FAIL", kv::name_of(fmt).data(), k_strip_kv, rl2, mabs);
            }
        }
    }
    if (!fast) vram.check_clean("seal_heavy_tailed_outliers_and_multichunk");
    return ok;
}

bool test_seal_solo_wide_stash_commit_parity(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    bool ok = true;
    {
        const attn::GqaShape shape =
            fast ? attn::GqaShape{2, 1, 256} : attn::GqaShape{16, 2, 256};
        constexpr int k_pos0 = 260;
        constexpr int k_max_m = 64;
        constexpr int k_total = k_pos0 + k_max_m;
        constexpr int k_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
        const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));

        const auto h_k = randn_bf16(
            rng, static_cast<std::size_t>(k_total) * shape.kv_heads * shape.head_dim, 0.4);
        const auto h_v = randn_bf16(
            rng, static_cast<std::size_t>(k_total) * shape.kv_heads * shape.head_dim, 0.4);
        const auto h_q = randn_bf16(
            rng, static_cast<std::size_t>(k_max_m) * shape.q_heads * shape.head_dim, 0.4);
        const auto h_q_next = randn_bf16(
            rng, static_cast<std::size_t>(shape.q_heads * shape.head_dim), 0.4);
        DeviceArray<uint16_t> d_k_in(to_bf16(h_k));
        DeviceArray<uint16_t> d_v_in(to_bf16(h_v));
        DeviceArray<uint16_t> d_q(to_bf16(h_q));
        DeviceArray<uint16_t> d_q_next(to_bf16(h_q_next));

        std::vector<int32_t> h_bt(static_cast<std::size_t>(k_pages));
        for (int p = 0; p < k_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_pages - 1 - p;
        DeviceArray<int32_t> d_bt(h_bt);

        const std::vector<int> wide_ms = fast ? std::vector<int>{9, 17}
                                              : std::vector<int>{9, 16, 32, 64};
        for (kv::Format fmt :
             {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            const std::size_t k_pb =
                attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
            const std::size_t v_pb =
                attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
            const std::size_t a_pb =
                attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
            const std::size_t sink_b = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim);
            const std::size_t win_b = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim);

            constexpr int k_accepted = 7;
            DeviceArray<uint8_t> dk_base(k_pages * k_pb), dv_base(k_pages * v_pb),
                da_base(k_pages * a_pb);
            DeviceArray<uint16_t> dks_base(sink_b / 2), dvs_base(sink_b / 2);
            DeviceArray<uint16_t> dkw_base(win_b / 2), dvw_base(win_b / 2);
            dk_base.zero(ctx.stream.get());
            dv_base.zero(ctx.stream.get());
            da_base.zero(ctx.stream.get());
            dks_base.zero(ctx.stream.get());
            dvs_base.zero(ctx.stream.get());
            dkw_base.zero(ctx.stream.get());
            dvw_base.zero(ctx.stream.get());
            attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = d_k_in.get(),
                 .v = d_v_in.get(),
                 .tokens = k_pos0,
                 .pos0 = 0,
                 .block_table = d_bt.get(),
                 .max_pages = k_pages,
                 .k_cache = dk_base.get(),
                 .v_cache = dv_base.get(),
                 .aux_cache = da_base.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                 .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
                 .k_sink = dks_base.get(),
                 .v_sink = dvs_base.get(),
                 .k_win = dkw_base.get(),
                 .v_win = dvw_base.get(),
                 .shape = shape},
                ctx.stream.get());

            DeviceArray<uint8_t> dk_r(k_pages * k_pb), dv_r(k_pages * v_pb), da_r(k_pages * a_pb);
            DeviceArray<uint16_t> dks_r(sink_b / 2), dvs_r(sink_b / 2);
            DeviceArray<uint16_t> dkw_r(win_b / 2), dvw_r(win_b / 2);
            attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = d_k_in.get(),
                 .v = d_v_in.get(),
                 .tokens = k_pos0 + k_accepted,
                 .pos0 = 0,
                 .block_table = d_bt.get(),
                 .max_pages = k_pages,
                 .k_cache = dk_r.get(),
                 .v_cache = dv_r.get(),
                 .aux_cache = da_r.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                 .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
                 .k_sink = dks_r.get(),
                 .v_sink = dvs_r.get(),
                 .k_win = dkw_r.get(),
                 .v_win = dvw_r.get(),
                 .shape = shape},
                ctx.stream.get());

            kernels::SlotInput next_slot{};
            next_slot.slot_id = 0;
            next_slot.seq_tokens = k_pos0 + k_accepted - 1;
            next_slot.offset_rows = 0;
            next_slot.draft_tokens = 0;
            DeviceArray<kernels::SlotInput> d_next_slots(std::vector<kernels::SlotInput>{next_slot});
            DeviceArray<uint8_t> d_ws_ref(attn::gqa_decode_paged_scratch_bytes(1, shape));
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(shape.q_heads * shape.head_dim));
            attn::GqaDecodePaged dec_ref{};
            dec_ref.q = d_q_next.get();
            dec_ref.format = fmt;
            dec_ref.k_cache = dk_r.get();
            dec_ref.v_cache = dv_r.get();
            dec_ref.aux_cache = da_r.get();
            dec_ref.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            dec_ref.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            dec_ref.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            dec_ref.k_sink_base = dks_r.get();
            dec_ref.v_sink_base = dvs_r.get();
            dec_ref.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
            dec_ref.k_win_base = dkw_r.get();
            dec_ref.v_win_base = dvw_r.get();
            dec_ref.win_slot_stride_bytes = static_cast<int64_t>(win_b);
            dec_ref.block_tables = d_bt.get();
            dec_ref.max_pages_per_slot = k_pages;
            dec_ref.slots_dev = d_next_slots.get();
            dec_ref.bucket_slots = 1;
            dec_ref.max_rows = 1;
            dec_ref.max_slot_m = 1;
            dec_ref.scale = scale;
            dec_ref.scratch = d_ws_ref.get();
            dec_ref.scratch_bytes = d_ws_ref.bytes();
            dec_ref.out = d_out_ref.get();
            dec_ref.shape = shape;
            dec_ref.sms = 128;
            attn::gqa_decode_paged(dec_ref, ctx.stream.get());
            ctx.sync();
            const auto ref = bf16_download(d_out_ref);
            const auto ref_d = to_f64(ref);

            for (const int m : wide_ms) {
                const int accepted = std::min(m, k_accepted);
                DeviceArray<uint8_t> dk(k_pages * k_pb), dv(k_pages * v_pb), da(k_pages * a_pb);
                DeviceArray<uint16_t> dks(sink_b / 2), dvs(sink_b / 2);
                DeviceArray<uint16_t> dkw(win_b / 2), dvw(win_b / 2);
                CUDA_CHECK(cudaMemcpyAsync(dk.get(), dk_base.get(), dk.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dv.get(), dv_base.get(), dv.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(da.get(), da_base.get(), da.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dks.get(), dks_base.get(), dks.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dvs.get(), dvs_base.get(), dvs.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dkw.get(), dkw_base.get(), dkw.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dvw.get(), dvw_base.get(), dvw.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                DeviceArray<uint16_t> d_stash(
                    static_cast<std::size_t>(m) * 2u * shape.kv_heads * shape.head_dim);
                d_stash.poison(0x7Fu, ctx.stream.get());

                kernels::SlotInput slot{};
                slot.slot_id = 0;
                slot.seq_tokens = k_pos0;
                slot.offset_rows = 0;
                slot.draft_tokens = m - 1;
                DeviceArray<kernels::SlotInput> d_slots(std::vector<kernels::SlotInput>{slot});
                DeviceArray<int32_t> d_acc(std::vector<int32_t>{accepted});

                const std::size_t kv_off =
                    static_cast<std::size_t>(k_pos0) * shape.kv_heads * shape.head_dim;
                attn::GqaPackKvSlots pks{};
                pks.format = fmt;
                pks.k = d_k_in.get() + kv_off;
                pks.v = d_v_in.get() + kv_off;
                pks.slots_dev = d_slots.get();
                pks.bucket_slots = 1;
                pks.max_rows = m;
                pks.block_tables = d_bt.get();
                pks.max_pages_per_slot = k_pages;
                pks.k_cache = dk.get();
                pks.v_cache = dv.get();
                pks.aux_cache = da.get();
                pks.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                pks.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                pks.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                pks.k_sink_base = dks.get();
                pks.v_sink_base = dvs.get();
                pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
                pks.k_win_base = dkw.get();
                pks.v_win_base = dvw.get();
                pks.win_slot_stride_bytes = static_cast<int64_t>(win_b);
                pks.seal_kv_stash = d_stash.get();
                pks.shape = shape;
                attn::gqa_pack_kv_slots(pks, ctx.stream.get());

                DeviceArray<uint8_t> d_ws(attn::gqa_decode_paged_scratch_bytes(m, shape));
                DeviceArray<uint16_t> d_ver_out(
                    static_cast<std::size_t>(m) * shape.q_heads * shape.head_dim);
                attn::GqaDecodePaged dec{};
                dec.q = d_q.get();
                dec.format = fmt;
                dec.k_cache = dk.get();
                dec.v_cache = dv.get();
                dec.aux_cache = da.get();
                dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                dec.k_sink_base = dks.get();
                dec.v_sink_base = dvs.get();
                dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
                dec.k_win_base = dkw.get();
                dec.v_win_base = dvw.get();
                dec.win_slot_stride_bytes = static_cast<int64_t>(win_b);
                dec.seal_kv_stash = d_stash.get();
                dec.block_tables = d_bt.get();
                dec.max_pages_per_slot = k_pages;
                dec.slots_dev = d_slots.get();
                dec.bucket_slots = 1;
                dec.max_rows = m;
                dec.max_slot_m = m;
                dec.scale = scale;
                dec.scratch = d_ws.get();
                dec.scratch_bytes = d_ws.bytes();
                dec.out = d_ver_out.get();
                dec.shape = shape;
                dec.sms = 128;
                attn::gqa_decode_paged(dec, ctx.stream.get());

                attn::GqaSealCommitSlots sc{};
                sc.layers = 1;
                sc.slots_dev = d_slots.get();
                sc.slot_accepted_dev = d_acc.get();
                sc.bucket_slots = 1;
                sc.seal_kv_stash[0] = d_stash.get();
                sc.k_sink_base[0] = dks.get();
                sc.v_sink_base[0] = dvs.get();
                sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
                sc.k_win_base[0] = dkw.get();
                sc.v_win_base[0] = dvw.get();
                sc.win_slot_stride_bytes = static_cast<int64_t>(win_b);
                sc.shape = shape;
                attn::gqa_seal_commit_slots(sc, ctx.stream.get());

                attn::GqaSealStepSlots ss{};
                ss.format = fmt;
                ss.layers = 1;
                ss.slots_dev = d_slots.get();
                ss.slot_accepted_dev = d_acc.get();
                ss.bucket_slots = 1;
                ss.block_tables = d_bt.get();
                ss.max_pages_per_slot = k_pages;
                ss.k_cache[0] = dk.get();
                ss.v_cache[0] = dv.get();
                ss.aux_cache[0] = da.get();
                ss.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                ss.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                ss.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                ss.k_win_base[0] = dkw.get();
                ss.v_win_base[0] = dvw.get();
                ss.win_slot_stride_bytes = static_cast<int64_t>(win_b);
                ss.shape = shape;
                attn::gqa_seal_step_slots(ss, ctx.stream.get());

                DeviceArray<uint16_t> d_out_got(
                    static_cast<std::size_t>(shape.q_heads * shape.head_dim));
                attn::GqaDecodePaged dec_next = dec;
                dec_next.q = d_q_next.get();
                dec_next.seal_kv_stash = nullptr;
                dec_next.slots_dev = d_next_slots.get();
                dec_next.max_rows = 1;
                dec_next.max_slot_m = 1;
                dec_next.out = d_out_got.get();
                attn::gqa_decode_paged(dec_next, ctx.stream.get());
                ctx.sync();

                const auto ver_f = bf16_download(d_ver_out);
                bool finite_ver = true;
                for (float v : ver_f) finite_ver &= std::isfinite(v);
                const auto got = bf16_download(d_out_got);
                const double rl2 = rel_l2(got, ref_d);
                const bool pass = finite_ver && std::isfinite(rl2) && rl2 < 2e-3;
                ok &= pass;
                std::printf("%s seal_solo_wide_stash_commit %s m=%d acc=%d rel_l2=%.6f\n",
                            pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), m, accepted, rl2);
            }
        }
    }
    if (!fast) vram.check_clean("seal_solo_wide_stash_commit_parity");
    return ok;
}

bool test_seal_long_context_prefill_perf_and_parity(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    bool ok = true;
    {
        const attn::GqaShape k_shape =
            fast ? attn::GqaShape{2, 1, 256} : attn::GqaShape{16, 2, 256};
        const int q_tokens = fast ? 32 : 2048;
        const int top_blocks = fast ? 32 : 128;
        constexpr int k_cr = 16;
        const int budget = top_blocks * k_cr;
        const int phys_pages = fast ? 25 : 256;
        const int phys_tokens = phys_pages * attn::k_kv_page_tokens;

        const auto kh = randn_bf16(
            rng, static_cast<std::size_t>(phys_tokens) * k_shape.kv_heads * k_shape.head_dim,
            0.35);
        const auto vh = randn_bf16(
            rng, static_cast<std::size_t>(phys_tokens) * k_shape.kv_heads * k_shape.head_dim,
            0.35);
        const auto qh = randn_bf16(
            rng, static_cast<std::size_t>(q_tokens) * k_shape.q_heads * k_shape.head_dim, 0.35);
        DeviceArray<uint16_t> d_k_in(to_bf16(kh));
        DeviceArray<uint16_t> d_v_in(to_bf16(vh));
        DeviceArray<uint16_t> d_q(to_bf16(qh));

        auto time_ms = [&](auto&& fn, int iters) -> float {
            if (fast) {
                fn();
                ctx.sync();
                return 0.0f;
            }
            fn();
            ctx.sync();
            cuda::Event ev0 = cuda::Event::create(0);
            cuda::Event ev1 = cuda::Event::create(0);
            ev0.record(ctx.stream.get());
            for (int i = 0; i < iters; ++i) fn();
            ev1.record(ctx.stream.get());
            cuda::sync_diagnostic(ev1);
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
            return ms / static_cast<float>(iters);
        };

        const std::vector<int> kv_lens = fast ? std::vector<int>{16640}
                                              : std::vector<int>{42000, 104339};
        const std::vector<kv::Format> fmts = {kv::Format::seal42, kv::Format::seal2};

        for (const kv::Format fmt : fmts) {
            DeviceArray<uint8_t> dk(
                attn::gqa_k_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim));
            DeviceArray<uint8_t> dv(
                attn::gqa_v_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim));
            DeviceArray<uint8_t> da(
                attn::gqa_aux_bytes(fmt, phys_tokens, k_shape.kv_heads, k_shape.head_dim));
            DeviceArray<uint16_t> dks(
                attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dvs(
                attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dkw(
                attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);
            DeviceArray<uint16_t> dvw(
                attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim) / 2);

            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = d_k_in.get();
            pk.v = d_v_in.get();
            pk.tokens = phys_tokens;
            pk.pos0 = 0;
            pk.k_cache = dk.get();
            pk.v_cache = dv.get();
            pk.aux_cache = da.get();
            pk.k_sink = dks.get();
            pk.v_sink = dvs.get();
            pk.k_win = dkw.get();
            pk.v_win = dvw.get();
            pk.shape = k_shape;
            attn::gqa_pack_kv(pk, ctx.stream.get());

            DeviceArray<uint16_t> d_out_plan(
                static_cast<std::size_t>(q_tokens) * k_shape.q_heads * k_shape.head_dim);
            DeviceArray<uint16_t> d_out_ref(d_out_plan.count());

            for (const int kv_len : kv_lens) {
                const int pos0 = kv_len - q_tokens;
                const int max_pages = (kv_len + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
                DeviceArray<int32_t> d_bt(
                    make_aliased_sealed_block_table(max_pages, phys_tokens));

                const std::size_t ws_bytes = attn::gqa_prefill_scratch_bytes(fmt, kv_len, k_shape);
                DeviceArray<uint8_t> d_ws(ws_bytes);

                auto run_and_verify = [&](const char* label, const int32_t* sel, int iters) {
                    attn::GqaPrefill pf{};
                    pf.q = d_q.get();
                    pf.format = fmt;
                    pf.k_cache = dk.get();
                    pf.v_cache = dv.get();
                    pf.aux_cache = da.get();
                    pf.k_sink = dks.get();
                    pf.v_sink = dvs.get();
                    pf.k_win = dkw.get();
                    pf.v_win = dvw.get();
                    pf.tokens = q_tokens;
                    pf.pos0 = pos0;
                    pf.kv_len = kv_len;
                    pf.shape = k_shape;
                    pf.block_table = d_bt.get();
                    pf.max_pages = max_pages;
                    if (sel != nullptr) {
                        pf.selected_blocks = sel;
                        pf.top_blocks = top_blocks;
                        pf.compress_ratio = k_cr;
                        pf.budget_tokens = budget;
                    }

                    int fallback_hits = 0;
                    const float planned_ms = time_ms(
                        [&] {
                            perf::RequestScope req_scope;
                            pf.scratch = d_ws.get();
                            pf.scratch_bytes = ws_bytes;
                            pf.out = d_out_plan.get();
                            attn::gqa_prefill(pf, ctx.stream.get());
                            for (int i = 0; i < req_scope.note_count; ++i) {
                                if (req_scope.notes[static_cast<std::size_t>(i)].tag ==
                                    "seal_unpack_fallback") {
                                    ++fallback_hits;
                                }
                            }
                        },
                        iters);

                    const float inline_ms = time_ms(
                        [&] {
                            perf::RequestScope inline_scope;
                            pf.scratch = nullptr;
                            pf.scratch_bytes = 0;
                            pf.out = d_out_ref.get();
                            attn::gqa_prefill(pf, ctx.stream.get());
                        },
                        iters);

                    const auto got = bf16_download(d_out_plan);
                    const auto ref = to_f64(bf16_download(d_out_ref));
                    const double rl2 = rel_l2(got, ref);
                    const double mabs = max_abs(got, ref);
                    const bool pass =
                        (fallback_hits == 0) && std::isfinite(rl2) && rl2 < 1e-2 && mabs < 2e-2;
                    ok &= pass;
                    std::printf(
                        "%s %s %s kv=%d ws=%.1fMiB planned=%.2fms "
                        "inline=%.2fms fallback=%d rel_l2=%.5f max_abs=%.5f\n",
                        pass ? "PASS" : "FAIL", label, kv::name_of(fmt).data(), kv_len,
                        static_cast<double>(ws_bytes) / (1024.0 * 1024.0), planned_ms, inline_ms,
                        fallback_hits, rl2, mabs);
                };

                const int n_blks = pos0 / k_cr;
                const int q1 = top_blocks / 4;
                const int q2 = top_blocks / 2;
                for (const int mode : {0, 1}) {
                    std::vector<int32_t> h_sel(
                        static_cast<std::size_t>(q_tokens) * top_blocks, 0);
                    for (int qi = 0; qi < q_tokens; ++qi) {
                        const int max_b = (pos0 + qi) / k_cr;
                        for (int b = 0; b < top_blocks; ++b) {
                            int blk = 0;
                            if (mode == 0) {
                                if (b < q1) {
                                    blk = b;
                                } else if (b < q2) {
                                    blk = std::max(0, max_b - 1 - (b - q1));
                                } else {
                                    blk = ((qi / 32) * 17 + (b - q2) * 31) % std::max(1, max_b);
                                }
                            } else {
                                blk = static_cast<int>(
                                    (static_cast<uint64_t>(qi) * 131u +
                                     static_cast<uint64_t>(b) * 977u) %
                                    static_cast<uint64_t>(std::max(1, n_blks)));
                            }
                            h_sel[static_cast<std::size_t>(qi) * top_blocks + b] = blk;
                        }
                    }
                    DeviceArray<int32_t> d_sel(h_sel);
                    run_and_verify(
                        mode == 0 ? "seal_sparse_longctx(corr)" : "seal_sparse_longctx(spread)",
                        d_sel.get(), fast ? 1 : 3);
                }

                run_and_verify("seal_dense_longctx", nullptr, fast ? 1 : 2);
            }
        }
    }
    if (!fast) vram.check_clean("seal_long_context_prefill_perf_and_parity");
    return ok;
}

bool test_seal_dc_channel_rank2_outlier_and_fp16_clamp(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    const attn::GqaShape shape = fast ? attn::GqaShape{2, 1, 256} : attn::GqaShape{16, 2, 256};
    const int k_kv_len = fast ? 400 : 640;
    const int k_needle = fast ? 135 : 200;
    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const std::size_t kv_elems =
        static_cast<std::size_t>(k_kv_len) * shape.kv_heads * shape.head_dim;
    const std::size_t q_elems = static_cast<std::size_t>(shape.q_heads) * shape.head_dim;

    std::vector<float> h_k(kv_elems, 0.0f);
    std::vector<float> h_v(kv_elems, 0.0f);
    for (int t = 0; t < k_kv_len; ++t) {
        for (int g = 0; g < shape.kv_heads; ++g) {
            for (int d = 0; d < shape.head_dim; ++d) {
                const std::size_t i =
                    (static_cast<std::size_t>(t) * shape.kv_heads + g) * shape.head_dim + d;
                h_k[i] = round_bf16_f32(static_cast<float>(rng.normal() * 0.05));
                h_v[i] = round_bf16_f32(static_cast<float>(rng.normal() * 0.05));
            }
        }
    }
    for (int g = 0; g < shape.kv_heads; ++g) {
        const std::size_t base =
            (static_cast<std::size_t>(k_needle) * shape.kv_heads + g) * shape.head_dim;
        h_k[base + 0] = 16.0f;
        h_k[base + 128] = -16.0f;
        for (int d = 0; d < shape.head_dim; ++d) {
            h_v[base + d] = (d % 2 == 0) ? 2.5f : -2.5f;
        }
    }

    std::vector<float> h_q(q_elems, 0.0f);
    for (int h = 0; h < shape.q_heads; ++h) {
        const std::size_t base = static_cast<std::size_t>(h) * shape.head_dim;
        h_q[base + 0] = 4.0f;
        h_q[base + 128] = -4.0f;
    }

    bool ok = true;
    {
    DeviceArray<uint16_t> d_k(to_bf16(h_k)), d_v(to_bf16(h_v)), d_q(to_bf16(h_q));
    const int pages = k_kv_len / attn::k_kv_page_tokens;
    std::vector<int32_t> bt(static_cast<std::size_t>(pages));
    for (int p = 0; p < pages; ++p) bt[static_cast<std::size_t>(p)] = p;
    DeviceArray<int32_t> d_bt(bt);

    for (kv::Format fmt : {kv::Format::seal42, kv::Format::seal4}) {
        const std::size_t ks =
            attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t vs =
            attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t as =
            attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t sink_b = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim);
        const std::size_t win_b = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim);
        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(pages) * ks);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(pages) * vs);
        DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(pages) * as);
        DeviceArray<uint8_t> d_ks(sink_b), d_vs(sink_b), d_kw(win_b), d_vw(win_b);

        attn::GqaPackKvPaged pk{};
        pk.format = fmt;
        pk.k = d_k.get();
        pk.v = d_v.get();
        pk.tokens = k_kv_len;
        pk.pos0 = 0;
        pk.block_table = d_bt.get();
        pk.max_pages = pages;
        pk.k_cache = d_kc.get();
        pk.v_cache = d_vc.get();
        pk.aux_cache = d_ac.get();
        pk.k_sink = d_ks.get();
        pk.v_sink = d_vs.get();
        pk.k_win = d_kw.get();
        pk.v_win = d_vw.get();
        pk.k_page_stride_bytes = static_cast<int64_t>(ks);
        pk.v_page_stride_bytes = static_cast<int64_t>(vs);
        pk.aux_page_stride_bytes = static_cast<int64_t>(as);
        pk.shape = shape;
        attn::gqa_pack_kv_paged(pk, ctx.stream.get());

        DeviceArray<uint16_t> d_out_solo(q_elems), d_out_paged(q_elems);
        const std::size_t sb = attn::gqa_decode_scratch_bytes(1, shape);
        const std::size_t psb = attn::gqa_decode_paged_scratch_bytes(1, shape);
        DeviceArray<uint8_t> d_sc(sb), d_psc(psb);

        attn::GqaDecode gd{};
        gd.q = d_q.get();
        gd.m = 1;
        gd.format = fmt;
        gd.k_cache = d_kc.get();
        gd.v_cache = d_vc.get();
        gd.aux_cache = d_ac.get();
        gd.k_sink = d_ks.get();
        gd.v_sink = d_vs.get();
        gd.k_win = d_kw.get();
        gd.v_win = d_vw.get();
        gd.pos0 = k_kv_len - 1;
        gd.max_ctx_tokens = k_kv_len;
        gd.block_table = d_bt.get();
        gd.max_pages = pages;
        gd.scale = scale;
        gd.scratch = d_sc.get();
        gd.scratch_bytes = sb;
        gd.out = d_out_solo.get();
        gd.shape = shape;
        gd.sms = ctx.facts.sms;
        attn::gqa_decode(gd, ctx.stream.get());

        kernels::SlotInput sl{};
        sl.slot_id = 0;
        sl.seq_tokens = k_kv_len - 1;
        sl.offset_rows = 0;
        sl.draft_tokens = 0;
        DeviceArray<kernels::SlotInput> d_sl(std::vector<kernels::SlotInput>{sl});
        attn::GqaDecodePaged gp{};
        gp.q = d_q.get();
        gp.format = fmt;
        gp.k_cache = d_kc.get();
        gp.v_cache = d_vc.get();
        gp.aux_cache = d_ac.get();
        gp.k_sink_base = d_ks.get();
        gp.v_sink_base = d_vs.get();
        gp.k_win_base = d_kw.get();
        gp.v_win_base = d_vw.get();
        gp.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
        gp.win_slot_stride_bytes = static_cast<int64_t>(win_b);
        gp.k_page_stride_bytes = static_cast<int64_t>(ks);
        gp.v_page_stride_bytes = static_cast<int64_t>(vs);
        gp.aux_page_stride_bytes = static_cast<int64_t>(as);
        gp.block_tables = d_bt.get();
        gp.max_pages_per_slot = pages;
        gp.slots_dev = d_sl.get();
        gp.bucket_slots = 1;
        gp.max_rows = 1;
        gp.max_slot_m = 1;
        gp.scale = scale;
        gp.scratch = d_psc.get();
        gp.scratch_bytes = psb;
        gp.out = d_out_paged.get();
        gp.shape = shape;
        gp.sms = ctx.facts.sms;
        attn::gqa_decode_paged(gp, ctx.stream.get());
        ctx.sync();

        const auto solo_f = bf16_download(d_out_solo);
        const auto paged_f = bf16_download(d_out_paged);
        double dot_solo = 0.0;
        double dot_paged = 0.0;
        double norm_v = 0.0;
        double norm_solo = 0.0;
        double norm_paged = 0.0;
        bool all_finite = true;
        for (int d = 0; d < shape.head_dim; ++d) {
            const float tv = (d % 2 == 0) ? 2.5f : -2.5f;
            const float sv = solo_f[static_cast<std::size_t>(d)];
            const float pv = paged_f[static_cast<std::size_t>(d)];
            all_finite &= std::isfinite(sv) && std::isfinite(pv);
            dot_solo += static_cast<double>(tv) * sv;
            dot_paged += static_cast<double>(tv) * pv;
            norm_v += static_cast<double>(tv) * tv;
            norm_solo += static_cast<double>(sv) * sv;
            norm_paged += static_cast<double>(pv) * pv;
        }
        const double cos_solo =
            (norm_solo > 0.0) ? (dot_solo / std::sqrt(norm_v * norm_solo)) : 0.0;
        const double cos_paged =
            (norm_paged > 0.0) ? (dot_paged / std::sqrt(norm_v * norm_paged)) : 0.0;
        const bool pass = all_finite && cos_solo > 0.90 && cos_paged > 0.90;
        ok &= pass;
        std::printf("%s seal_dc_rank2_outlier %s cos_solo=%.4f cos_paged=%.4f\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), cos_solo, cos_paged);
    }

    {
        std::vector<float> h_v_huge = h_v;
        for (int g = 0; g < shape.kv_heads; ++g) {
            const std::size_t base =
                (static_cast<std::size_t>(k_needle) * shape.kv_heads + g) * shape.head_dim;
            for (int d = 0; d < shape.head_dim; ++d) h_v_huge[base + d] = 200000.0f;
        }
        DeviceArray<uint16_t> d_vh(to_bf16(h_v_huge));
        const kv::Format fmt = kv::Format::seal42;
        const std::size_t ks =
            attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t vs =
            attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t as =
            attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t sink_b = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim);
        const std::size_t win_b = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim);
        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(pages) * ks);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(pages) * vs);
        DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(pages) * as);
        DeviceArray<uint8_t> d_ks(sink_b), d_vs(sink_b), d_kw(win_b), d_vw(win_b);
        attn::GqaPackKvPaged pk{};
        pk.format = fmt;
        pk.k = d_k.get();
        pk.v = d_vh.get();
        pk.tokens = k_kv_len;
        pk.pos0 = 0;
        pk.block_table = d_bt.get();
        pk.max_pages = pages;
        pk.k_cache = d_kc.get();
        pk.v_cache = d_vc.get();
        pk.aux_cache = d_ac.get();
        pk.k_sink = d_ks.get();
        pk.v_sink = d_vs.get();
        pk.k_win = d_kw.get();
        pk.v_win = d_vw.get();
        pk.k_page_stride_bytes = static_cast<int64_t>(ks);
        pk.v_page_stride_bytes = static_cast<int64_t>(vs);
        pk.aux_page_stride_bytes = static_cast<int64_t>(as);
        pk.shape = shape;
        attn::gqa_pack_kv_paged(pk, ctx.stream.get());

        DeviceArray<uint16_t> d_out_solo(q_elems), d_out_paged(q_elems);
        DeviceArray<uint8_t> d_sc(attn::gqa_decode_scratch_bytes(1, shape));
        DeviceArray<uint8_t> d_psc(attn::gqa_decode_paged_scratch_bytes(1, shape));
        attn::GqaDecode gd{};
        gd.q = d_q.get();
        gd.m = 1;
        gd.format = fmt;
        gd.k_cache = d_kc.get();
        gd.v_cache = d_vc.get();
        gd.aux_cache = d_ac.get();
        gd.k_sink = d_ks.get();
        gd.v_sink = d_vs.get();
        gd.k_win = d_kw.get();
        gd.v_win = d_vw.get();
        gd.pos0 = k_kv_len - 1;
        gd.max_ctx_tokens = k_kv_len;
        gd.block_table = d_bt.get();
        gd.max_pages = pages;
        gd.scale = scale;
        gd.scratch = d_sc.get();
        gd.scratch_bytes = d_sc.bytes();
        gd.out = d_out_solo.get();
        gd.shape = shape;
        gd.sms = ctx.facts.sms;
        attn::gqa_decode(gd, ctx.stream.get());

        kernels::SlotInput sl{};
        sl.slot_id = 0;
        sl.seq_tokens = k_kv_len - 1;
        sl.offset_rows = 0;
        sl.draft_tokens = 0;
        DeviceArray<kernels::SlotInput> d_sl(std::vector<kernels::SlotInput>{sl});
        attn::GqaDecodePaged gp{};
        gp.q = d_q.get();
        gp.format = fmt;
        gp.k_cache = d_kc.get();
        gp.v_cache = d_vc.get();
        gp.aux_cache = d_ac.get();
        gp.k_sink_base = d_ks.get();
        gp.v_sink_base = d_vs.get();
        gp.k_win_base = d_kw.get();
        gp.v_win_base = d_vw.get();
        gp.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
        gp.win_slot_stride_bytes = static_cast<int64_t>(win_b);
        gp.k_page_stride_bytes = static_cast<int64_t>(ks);
        gp.v_page_stride_bytes = static_cast<int64_t>(vs);
        gp.aux_page_stride_bytes = static_cast<int64_t>(as);
        gp.block_tables = d_bt.get();
        gp.max_pages_per_slot = pages;
        gp.slots_dev = d_sl.get();
        gp.bucket_slots = 1;
        gp.max_rows = 1;
        gp.max_slot_m = 1;
        gp.scale = scale;
        gp.scratch = d_psc.get();
        gp.scratch_bytes = d_psc.bytes();
        gp.out = d_out_paged.get();
        gp.shape = shape;
        gp.sms = ctx.facts.sms;
        attn::gqa_decode_paged(gp, ctx.stream.get());
        ctx.sync();

        bool no_nan = true;
        for (float v : bf16_download(d_out_solo)) no_nan &= !std::isnan(v);
        for (float v : bf16_download(d_out_paged)) no_nan &= !std::isnan(v);
        ok &= no_nan;
        std::printf("%s seal_fp16_pav_clamp_no_nan\n", no_nan ? "PASS" : "FAIL");
    }
    }

    if (!fast) vram.check_clean("seal_dc_channel_rank2_outlier_and_fp16_clamp");
    return ok;
}

std::vector<int32_t> make_scrambled_seal_pages(int logical_pages, int phys_pages, int salt) {
    SEPPIA_TEST_CHECK(phys_pages >= logical_pages && logical_pages > 0);
    std::vector<int32_t> pool(static_cast<std::size_t>(phys_pages));
    for (int i = 0; i < phys_pages; ++i) pool[static_cast<std::size_t>(i)] = i;
    uint64_t state = 0x517CC1B727220A95ULL ^ static_cast<uint64_t>(salt * 2654435761ULL + 31ULL);
    for (int i = phys_pages - 1; i > 0; --i) {
        state = math::splitmix64(state);
        const int j = static_cast<int>(state % static_cast<uint64_t>(i + 1));
        std::swap(pool[static_cast<std::size_t>(i)], pool[static_cast<std::size_t>(j)]);
    }
    bool all_id = true;
    for (int i = 0; i < logical_pages; ++i) {
        if (pool[static_cast<std::size_t>(i)] != i) {
            all_id = false;
            break;
        }
    }
    if (all_id && logical_pages >= 2) std::swap(pool[0], pool[1]);
    pool.resize(static_cast<std::size_t>(logical_pages));
    return pool;
}

std::vector<uint8_t> scatter_seal_pages(const std::vector<uint8_t>& contig,
                                        const std::vector<int32_t>& block_table, int phys_pages,
                                        std::size_t page_bytes, uint8_t poison = 0x5Au) {
    std::vector<uint8_t> out(static_cast<std::size_t>(phys_pages) * page_bytes, poison);
    for (std::size_t lp = 0; lp < block_table.size(); ++lp) {
        const std::size_t phys = static_cast<std::size_t>(block_table[lp]);
        std::memcpy(out.data() + phys * page_bytes, contig.data() + lp * page_bytes, page_bytes);
    }
    return out;
}

std::vector<uint8_t> gather_seal_pages(const std::vector<uint8_t>& paged,
                                       const std::vector<int32_t>& block_table,
                                       std::size_t page_bytes) {
    std::vector<uint8_t> out(block_table.size() * page_bytes, 0u);
    for (std::size_t lp = 0; lp < block_table.size(); ++lp) {
        const std::size_t phys = static_cast<std::size_t>(block_table[lp]);
        std::memcpy(out.data() + lp * page_bytes, paged.data() + phys * page_bytes, page_bytes);
    }
    return out;
}

bool test_paged_seal_dual_regime_and_graph(const GpuContext& ctx, Rng& rng, bool fast) {
    bool ok = true;
    const std::array<kv::Format, 4> fmts = {kv::Format::seal4, kv::Format::seal42,
                                            kv::Format::seal3, kv::Format::seal2};
    const std::array<uint64_t, 8> tmask_pat = {0x01ULL, 0x03ULL, 0x05ULL, 0x0BULL,
                                               0x13ULL, 0x25ULL, 0x4BULL, 0x85ULL};
    const std::array<int8_t, 8> pdelta_pat = {0, 1, 1, 2, 2, 2, 3, 2};
    DeviceArray<uint64_t> d_tmask(std::vector<uint64_t>(tmask_pat.begin(), tmask_pat.end()));
    DeviceArray<int8_t> d_pdelta(std::vector<int8_t>(pdelta_pat.begin(), pdelta_pat.end()));

    for (kv::Format fmt : fmts) {
        const kv::Spec sp = kv::spec(fmt);
        const std::size_t k_page_bytes = static_cast<std::size_t>(k_hkv) * sp.k_block_bytes;
        const std::size_t v_page_bytes = static_cast<std::size_t>(k_hkv) * sp.v_block_bytes;
        const std::size_t a_page_bytes = static_cast<std::size_t>(k_hkv) * sp.aux_block_bytes;

        const std::vector<int> active_regimes =
            fast ? ((fmt == kv::Format::seal4 || fmt == kv::Format::seal2)
                        ? std::vector<int>{400}
                        : std::vector<int>{13})
                 : std::vector<int>{13, 400};
        for (int p0 : active_regimes) {
            const int logical_pages = (p0 >= 400) ? 32 : 8;
            const int phys_pages = logical_pages + 6;
            const int cap_rows = logical_pages * k_blk;
            const std::vector<int32_t> bt =
                make_scrambled_seal_pages(logical_pages, phys_pages, static_cast<int>(fmt) * 53 + p0);
            DeviceArray<int32_t> d_bt(bt);

            auto dk_c = DeviceArray<uint8_t>::zeroed(static_cast<std::size_t>(logical_pages) *
                                                     k_page_bytes);
            auto dv_c = DeviceArray<uint8_t>::zeroed(static_cast<std::size_t>(logical_pages) *
                                                     v_page_bytes);
            auto da_c = DeviceArray<uint8_t>::zeroed(static_cast<std::size_t>(logical_pages) *
                                                     a_page_bytes);
            auto dks_c = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_p * k_d);
            auto dvs_c = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_p * k_d);
            auto dkw_c =
                DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
            auto dvw_c =
                DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

            const std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
            const std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
            DeviceArray<uint16_t> dk_in(to_bf16(kh));
            DeviceArray<uint16_t> dv_in(to_bf16(vh));
            pack_sealed_chunk(ctx, fmt, dk_in.get(), dv_in.get(), p0, 0, dk_c.get(), dv_c.get(),
                              da_c.get(), dks_c.get(), dvs_c.get(), dkw_c.get(), dvw_c.get());
            ctx.sync();

            const auto hk_contig = dk_c.download();
            const auto hv_contig = dv_c.download();
            const auto ha_contig = da_c.download();
            const auto hks_init = dks_c.download();
            const auto hvs_init = dvs_c.download();
            const auto hkw_init = dkw_c.download();
            const auto hvw_init = dvw_c.download();

            const auto hk_paged_init = scatter_seal_pages(hk_contig, bt, phys_pages, k_page_bytes, 0x3Cu);
            const auto hv_paged_init = scatter_seal_pages(hv_contig, bt, phys_pages, v_page_bytes, 0xC3u);
            const auto ha_paged_init = scatter_seal_pages(ha_contig, bt, phys_pages, a_page_bytes, 0x69u);

            const std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
            const std::vector<float> r_scale = randn(rng, k_hq * k_rd, 0.3, 1.0);
            const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
            const std::vector<float> k_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
            const std::vector<float> v_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
            const std::vector<float> conv_k = randn(rng, 3 * k_hkv * k_d, 0.3);
            const std::vector<float> conv_v = randn(rng, 3 * k_hkv * k_d, 0.3);
            DeviceArray<float> d_qs(q_scale), d_rs(r_scale), d_rp(rel_proj), d_kc(k_conv),
                d_vc(v_conv);
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{p0});

            const attn::WorkspaceBytes wb =
                attn::workspace_bytes(ctx.facts, ctx.paths, 8, cap_rows, fmt);
            DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
            auto d_cnt = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

            if (p0 >= 400) {
                const int step_p0 = 408;
                DeviceArray<int64_t> d_step_pos(std::vector<int64_t>{step_p0});
                DeviceArray<uint8_t> rk(hk_contig), rv(hv_contig), ra(ha_contig);
                DeviceArray<uint8_t> pk(hk_paged_init), pv(hv_paged_init), pa(ha_paged_init);
                DeviceArray<uint16_t> kw_buf(hkw_init), vw_buf(hvw_init);

                attn::SealStep s_ref{};
                s_ref.format = fmt;
                s_ref.pos = d_step_pos.get();
                s_ref.m = 8;
                s_ref.full_visits = 1;
                s_ref.k_cache[0] = rk.get();
                s_ref.v_cache[0] = rv.get();
                s_ref.aux_cache[0] = ra.get();
                s_ref.k_win[0] = kw_buf.get();
                s_ref.v_win[0] = vw_buf.get();
                attn::seal_step(s_ref, ctx.stream.get());

                attn::SealStep s_pg = s_ref;
                s_pg.k_cache[0] = pk.get();
                s_pg.v_cache[0] = pv.get();
                s_pg.aux_cache[0] = pa.get();
                s_pg.block_table = d_bt.get();
                s_pg.max_pages = logical_pages;
                attn::seal_step(s_pg, ctx.stream.get());
                ctx.sync();

                const bool step_ok =
                    (gather_seal_pages(pk.download(), bt, k_page_bytes) == rk.download()) &&
                    (gather_seal_pages(pv.download(), bt, v_page_bytes) == rv.download()) &&
                    (gather_seal_pages(pa.download(), bt, a_page_bytes) == ra.download());
                if (!step_ok) {
                    std::fprintf(stderr, "FAIL paged seal_step %s\n",
                                 std::string(kv::name_of(fmt)).c_str());
                    ok = false;
                }
            }

            const std::vector<int> active_m =
                fast ? ((fmt == kv::Format::seal4 || fmt == kv::Format::seal2)
                            ? std::vector<int>{1, 8}
                            : std::vector<int>{8})
                     : std::vector<int>{1, 4, 8};
            for (int m : active_m) {
                const std::vector<bool> tree_modes =
                    (m == 1) ? std::vector<bool>{false}
                             : (fast ? std::vector<bool>{true} : std::vector<bool>{false, true});
                for (bool use_tree : tree_modes) {
                    const std::vector<float> proj = randn(rng, static_cast<std::size_t>(m) * k_cols, 0.4);
                    DeviceArray<float> d_proj(proj);

                    DeviceArray<uint8_t> rk(hk_contig), rv(hv_contig), ra(ha_contig);
                    DeviceArray<uint16_t> rks(hks_init), rvs(hvs_init), rkw(hkw_init), rvw(hvw_init);
                    DeviceArray<float> rck(conv_k), rcv(conv_v);
                    DeviceArray<uint16_t> rout(static_cast<std::size_t>(m) * k_hq * k_d);

                    DeviceArray<uint8_t> pk(hk_paged_init), pv(hv_paged_init), pa(ha_paged_init);
                    DeviceArray<uint16_t> pks(hks_init), pvs(hvs_init), pkw(hkw_init), pvw(hvw_init);
                    DeviceArray<float> pck(conv_k), pcv(conv_v);
                    DeviceArray<uint16_t> pout(static_cast<std::size_t>(m) * k_hq * k_d);

                    attn::Decode base{};
                    base.proj = d_proj.get();
                    base.m = m;
                    base.q_scale = d_qs.get();
                    base.r_scale = d_rs.get();
                    base.rel_proj = d_rp.get();
                    base.k_conv = d_kc.get();
                    base.v_conv = d_vc.get();
                    base.format = fmt;
                    base.cache_rows = cap_rows;
                    base.pos = d_pos.get();
                    base.window = 0;
                    base.log_scaling = true;
                    base.tree_mask = use_tree ? d_tmask.get() : nullptr;
                    base.pos_delta = use_tree ? d_pdelta.get() : nullptr;
                    base.workspace = {d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};

                    attn::Decode ref_d = base;
                    ref_d.conv_k_state = rck.get();
                    ref_d.conv_v_state = rcv.get();
                    ref_d.k_cache = rk.get();
                    ref_d.v_cache = rv.get();
                    ref_d.aux_cache = ra.get();
                    ref_d.k_sink = rks.get();
                    ref_d.v_sink = rvs.get();
                    ref_d.k_win = rkw.get();
                    ref_d.v_win = rvw.get();
                    ref_d.out = rout.get();
                    attn::decode(ref_d, ctx.facts, ctx.paths, ctx.stream.get());

                    attn::Decode pg_d = base;
                    pg_d.conv_k_state = pck.get();
                    pg_d.conv_v_state = pcv.get();
                    pg_d.k_cache = pk.get();
                    pg_d.v_cache = pv.get();
                    pg_d.aux_cache = pa.get();
                    pg_d.k_sink = pks.get();
                    pg_d.v_sink = pvs.get();
                    pg_d.k_win = pkw.get();
                    pg_d.v_win = pvw.get();
                    pg_d.block_table = d_bt.get();
                    pg_d.max_pages = logical_pages;
                    pg_d.out = pout.get();
                    attn::decode(pg_d, ctx.facts, ctx.paths, ctx.stream.get());
                    ctx.sync();

                    const auto rf = bf16_download(rout);
                    const auto pf = bf16_download(pout);
                    double max_diff = 0.0;
                    for (std::size_t i = 0; i < rf.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(static_cast<double>(rf[i]) -
                                                                static_cast<double>(pf[i])));
                    }
                    const bool match = (max_diff <= 1e-5) &&
                                       (rks.download() == pks.download()) &&
                                       (rvs.download() == pvs.download()) &&
                                       (rkw.download() == pkw.download()) &&
                                       (rvw.download() == pvw.download());
                    if (!match) {
                        std::fprintf(stderr, "FAIL paged seal %s p0=%d m=%d tree=%d max_diff=%.3e\n",
                                     std::string(kv::name_of(fmt)).c_str(), p0, m,
                                     use_tree ? 1 : 0, max_diff);
                        ok = false;
                    }

                    if (m == 8 && use_tree && (!fast || fmt == kv::Format::seal4)) {
                        const std::vector<float> fproj = randn(rng, k_cols, 0.4);
                        DeviceArray<float> d_fproj(fproj);
                        DeviceArray<int64_t> d_fpos(std::vector<int64_t>{p0 + 4});
                        for (bool use_pos_dev : {false, true}) {
                            DeviceArray<uint16_t> c_rks(rks.download()), c_rvs(rvs.download()),
                                c_rkw(rkw.download()), c_rvw(rvw.download());
                            DeviceArray<uint16_t> c_pks(pks.download()), c_pvs(pvs.download()),
                                c_pkw(pkw.download()), c_pvw(pvw.download());

                            attn::CompactKv ck{};
                            ck.format = fmt;
                            ck.window = 0;
                            ck.pos0 = use_pos_dev ? 0 : p0;
                            ck.pos = use_pos_dev ? d_pos.get() : nullptr;
                            ck.m = 8;
                            ck.path_len = 4;
                            ck.path[0] = 0;
                            ck.path[1] = 2;
                            ck.path[2] = 5;
                            ck.path[3] = 7;

                            attn::CompactKv ck_ref = ck;
                            ck_ref.k_cache = rk.get();
                            ck_ref.v_cache = rv.get();
                            ck_ref.k_sink = c_rks.get();
                            ck_ref.v_sink = c_rvs.get();
                            ck_ref.k_win = c_rkw.get();
                            ck_ref.v_win = c_rvw.get();
                            attn::compact_kv(ck_ref, ctx.stream.get());

                            attn::CompactKv ck_pg = ck;
                            ck_pg.k_cache = pk.get();
                            ck_pg.v_cache = pv.get();
                            ck_pg.k_sink = c_pks.get();
                            ck_pg.v_sink = c_pvs.get();
                            ck_pg.k_win = c_pkw.get();
                            ck_pg.v_win = c_pvw.get();
                            ck_pg.block_table = d_bt.get();
                            ck_pg.max_pages = logical_pages;
                            attn::compact_kv(ck_pg, ctx.stream.get());

                            DeviceArray<float> fr_ck(conv_k), fr_cv(conv_v);
                            DeviceArray<float> fp_ck(conv_k), fp_cv(conv_v);
                            DeviceArray<uint16_t> fr_out(static_cast<std::size_t>(k_hq) * k_d);
                            DeviceArray<uint16_t> fp_out(static_cast<std::size_t>(k_hq) * k_d);

                            attn::Decode fd_ref = ref_d;
                            fd_ref.proj = d_fproj.get();
                            fd_ref.m = 1;
                            fd_ref.pos = d_fpos.get();
                            fd_ref.tree_mask = nullptr;
                            fd_ref.pos_delta = nullptr;
                            fd_ref.conv_k_state = fr_ck.get();
                            fd_ref.conv_v_state = fr_cv.get();
                            fd_ref.k_sink = c_rks.get();
                            fd_ref.v_sink = c_rvs.get();
                            fd_ref.k_win = c_rkw.get();
                            fd_ref.v_win = c_rvw.get();
                            fd_ref.out = fr_out.get();
                            attn::decode(fd_ref, ctx.facts, ctx.paths, ctx.stream.get());

                            attn::Decode fd_pg = pg_d;
                            fd_pg.proj = d_fproj.get();
                            fd_pg.m = 1;
                            fd_pg.pos = d_fpos.get();
                            fd_pg.tree_mask = nullptr;
                            fd_pg.pos_delta = nullptr;
                            fd_pg.conv_k_state = fp_ck.get();
                            fd_pg.conv_v_state = fp_cv.get();
                            fd_pg.k_sink = c_pks.get();
                            fd_pg.v_sink = c_pvs.get();
                            fd_pg.k_win = c_pkw.get();
                            fd_pg.v_win = c_pvw.get();
                            fd_pg.out = fp_out.get();
                            attn::decode(fd_pg, ctx.facts, ctx.paths, ctx.stream.get());
                            ctx.sync();

                            if (fp_out.download() != fr_out.download()) {
                                std::fprintf(stderr, "FAIL paged seal compact_kv %s p0=%d pos_dev=%d\n",
                                             std::string(kv::name_of(fmt)).c_str(), p0,
                                             use_pos_dev ? 1 : 0);
                                ok = false;
                            }
                        }
                    }
                }
            }
        }
    }

    {
        constexpr kv::Format k_fmt = kv::Format::seal4;
        const kv::Spec sp = kv::spec(k_fmt);
        const std::size_t k_page_bytes = static_cast<std::size_t>(k_hkv) * sp.k_block_bytes;
        const std::size_t v_page_bytes = static_cast<std::size_t>(k_hkv) * sp.v_block_bytes;
        const std::size_t a_page_bytes = static_cast<std::size_t>(k_hkv) * sp.aux_block_bytes;
        constexpr int k_p0 = 408;
        constexpr int k_logical_pages = 32;
        constexpr int k_phys_pages = 64;
        constexpr int k_cap_rows = k_logical_pages * k_blk;

        const auto bt1 = make_scrambled_seal_pages(k_logical_pages, k_phys_pages, 303);
        std::vector<int32_t> bt2(k_logical_pages);
        std::vector<bool> used(k_phys_pages, false);
        for (int32_t p : bt1) used[static_cast<std::size_t>(p)] = true;
        int nf = 0;
        for (int lp = 0; lp < k_logical_pages; ++lp) {
            while (used[static_cast<std::size_t>(nf)]) ++nf;
            bt2[static_cast<std::size_t>(lp)] = nf++;
        }
        std::reverse(bt2.begin(), bt2.end());

        auto pack_set = [&]() {
            auto dk = DeviceArray<uint8_t>::zeroed(k_logical_pages * k_page_bytes);
            auto dv = DeviceArray<uint8_t>::zeroed(k_logical_pages * v_page_bytes);
            auto da = DeviceArray<uint8_t>::zeroed(k_logical_pages * a_page_bytes);
            auto dks = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_p * k_d);
            auto dvs = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_p * k_d);
            auto dkw = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
            auto dvw = DeviceArray<uint16_t>::zeroed(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
            DeviceArray<uint16_t> kin(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_p0) * k_hkv * k_d, 0.5)));
            DeviceArray<uint16_t> vin(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_p0) * k_hkv * k_d, 0.5)));
            pack_sealed_chunk(ctx, k_fmt, kin.get(), vin.get(), k_p0, 0, dk.get(), dv.get(),
                              da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
            ctx.sync();
            return std::tuple{dk.download(), dv.download(), da.download(), dks.download(),
                              dvs.download(), dkw.download(), dvw.download()};
        };
        const auto [k1, v1, a1, ks1, vs1, kw1, vw1] = pack_set();
        const auto [k2, v2, a2, ks2, vs2, kw2, vw2] = pack_set();

        std::vector<uint8_t> k_pool(k_phys_pages * k_page_bytes, 0u);
        std::vector<uint8_t> v_pool(k_phys_pages * v_page_bytes, 0u);
        std::vector<uint8_t> a_pool(k_phys_pages * a_page_bytes, 0u);
        for (int lp = 0; lp < k_logical_pages; ++lp) {
            const std::size_t p1 = static_cast<std::size_t>(bt1[static_cast<std::size_t>(lp)]);
            const std::size_t p2 = static_cast<std::size_t>(bt2[static_cast<std::size_t>(lp)]);
            std::memcpy(k_pool.data() + p1 * k_page_bytes, k1.data() + lp * k_page_bytes, k_page_bytes);
            std::memcpy(v_pool.data() + p1 * v_page_bytes, v1.data() + lp * v_page_bytes, v_page_bytes);
            std::memcpy(a_pool.data() + p1 * a_page_bytes, a1.data() + lp * a_page_bytes, a_page_bytes);
            std::memcpy(k_pool.data() + p2 * k_page_bytes, k2.data() + lp * k_page_bytes, k_page_bytes);
            std::memcpy(v_pool.data() + p2 * v_page_bytes, v2.data() + lp * v_page_bytes, v_page_bytes);
            std::memcpy(a_pool.data() + p2 * a_page_bytes, a2.data() + lp * a_page_bytes, a_page_bytes);
        }

        const std::vector<float> proj = randn(rng, 8 * k_cols, 0.4);
        const std::vector<float> qs = randn(rng, k_hq * k_d, 0.3, 1.0);
        const std::vector<float> rs = randn(rng, k_hq * k_rd, 0.3, 1.0);
        const std::vector<float> rp = randn(rng, k_rd * k_re, 0.2);
        const std::vector<float> kc = randn(rng, 4 * k_hkv * k_d, 0.2);
        const std::vector<float> vc = randn(rng, 4 * k_hkv * k_d, 0.2);
        const std::vector<float> ck0 = randn(rng, 3 * k_hkv * k_d, 0.3);
        const std::vector<float> cv0 = randn(rng, 3 * k_hkv * k_d, 0.3);
        DeviceArray<float> d_proj(proj), d_qs(qs), d_rs(rs), d_rp(rp), d_kc(kc), d_vc(vc);
        DeviceArray<float> d_ck(ck0), d_cv(cv0);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_p0});
        DeviceArray<int32_t> d_bt(bt1);
        DeviceArray<uint8_t> d_kp(k_pool), d_vp(v_pool), d_ap(a_pool);
        DeviceArray<uint16_t> d_ks(ks1), d_vs(vs1), d_kw(kw1), d_vw(vw1);
        DeviceArray<uint16_t> d_out(8 * k_hq * k_d);

        const attn::WorkspaceBytes wb =
            attn::workspace_bytes(ctx.facts, ctx.paths, 8, k_cap_rows, k_fmt);
        DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
        auto d_cnt = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

        attn::SealStep ss{};
        ss.format = k_fmt;
        ss.pos = d_pos.get();
        ss.m = 8;
        ss.full_visits = 1;
        ss.k_cache[0] = d_kp.get();
        ss.v_cache[0] = d_vp.get();
        ss.aux_cache[0] = d_ap.get();
        ss.k_win[0] = d_kw.get();
        ss.v_win[0] = d_vw.get();
        ss.block_table = d_bt.get();
        ss.max_pages = k_logical_pages;

        attn::Decode gd{};
        gd.proj = d_proj.get();
        gd.m = 8;
        gd.q_scale = d_qs.get();
        gd.r_scale = d_rs.get();
        gd.rel_proj = d_rp.get();
        gd.k_conv = d_kc.get();
        gd.v_conv = d_vc.get();
        gd.conv_k_state = d_ck.get();
        gd.conv_v_state = d_cv.get();
        gd.k_cache = d_kp.get();
        gd.v_cache = d_vp.get();
        gd.aux_cache = d_ap.get();
        gd.k_sink = d_ks.get();
        gd.v_sink = d_vs.get();
        gd.k_win = d_kw.get();
        gd.v_win = d_vw.get();
        gd.format = k_fmt;
        gd.cache_rows = k_cap_rows;
        gd.pos = d_pos.get();
        gd.window = 0;
        gd.log_scaling = true;
        gd.block_table = d_bt.get();
        gd.max_pages = k_logical_pages;
        gd.workspace = {d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};
        gd.out = d_out.get();

        attn::seal_step(ss, ctx.stream.get());
        attn::decode(gd, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        d_kp.upload(k_pool);
        d_vp.upload(v_pool);
        d_ap.upload(a_pool);
        d_ks.upload(ks1);
        d_vs.upload(vs1);
        d_kw.upload(kw1);
        d_vw.upload(vw1);
        d_ck.upload(ck0);
        d_cv.upload(cv0);

        cuda::Graph graph;
        graph.capture(ctx.stream.get(), [&] {
            attn::seal_step(ss, ctx.stream.get());
            attn::decode(gd, ctx.facts, ctx.paths, ctx.stream.get());
        });
        graph.instantiate(ctx.stream.get());

        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto out1 = d_out.download();

        d_bt.upload(bt2);
        d_ks.upload(ks2);
        d_vs.upload(vs2);
        d_kw.upload(kw2);
        d_vw.upload(vw2);
        d_ck.upload(ck0);
        d_cv.upload(cv0);
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto out2 = d_out.download();

        DeviceArray<uint8_t> rk2(k2), rv2(v2), ra2(a2);
        DeviceArray<uint16_t> rks2(ks2), rvs2(vs2), rkw2(kw2), rvw2(vw2);
        DeviceArray<float> rck2(ck0), rcv2(cv0);
        DeviceArray<uint16_t> rout2(8 * k_hq * k_d);
        attn::SealStep rss = ss;
        rss.k_cache[0] = rk2.get();
        rss.v_cache[0] = rv2.get();
        rss.aux_cache[0] = ra2.get();
        rss.k_win[0] = rkw2.get();
        rss.v_win[0] = rvw2.get();
        rss.block_table = nullptr;
        rss.max_pages = 0;
        attn::Decode rgd = gd;
        rgd.conv_k_state = rck2.get();
        rgd.conv_v_state = rcv2.get();
        rgd.k_cache = rk2.get();
        rgd.v_cache = rv2.get();
        rgd.aux_cache = ra2.get();
        rgd.k_sink = rks2.get();
        rgd.v_sink = rvs2.get();
        rgd.k_win = rkw2.get();
        rgd.v_win = rvw2.get();
        rgd.block_table = nullptr;
        rgd.max_pages = 0;
        rgd.out = rout2.get();
        attn::seal_step(rss, ctx.stream.get());
        attn::decode(rgd, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        const bool graph_ok = (out2 == rout2.download()) && (out1 != out2);
        if (!graph_ok) {
            std::fprintf(stderr, "FAIL paged seal4 graph mutation\n");
            ok = false;
        }
        graph.close();
    }

    std::printf("%s paged_seal_dual_regime_and_graph\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool has_flag = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") has_flag = true;
    }
    const bool fast = has_flag || seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    return seppia::test::run("kernels_attn_seal", [fast] {
        GpuContext ctx;
        Rng rng(261202036ULL);
        bool ok = true;
        ok &= test_seal_lut_exact(ctx);
        ok &= test_seal_viterbi_b2_parity(ctx);
        ok &= test_pack_and_seal_step(ctx, rng, fast);
        ok &= test_compact_seal(ctx);
        ok &= test_seal_sparse_tight_vram_planned_scratch(ctx, rng, fast);
        ok &= test_seal_dense_strip_unpack_over_16k(ctx, rng, fast);
        ok &= test_seal_long_context_prefill_perf_and_parity(ctx, rng, fast);
        ok &= test_seal_heavy_tailed_outliers_and_multichunk(ctx, rng, fast);
        ok &= test_seal_solo_wide_stash_commit_parity(ctx, rng, fast);
        ok &= test_seal_dc_channel_rank2_outlier_and_fp16_clamp(ctx, rng, fast);
        ok &= test_paged_seal_dual_regime_and_graph(ctx, rng, fast);

        for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            ok &= run_decode_case(ctx, rng, fmt, 50, 1, false);
            if (fast) {
                PackedDecodeCache pre(ctx, rng, fmt, 176, 440);
                ok &= run_decode_case(ctx, rng, fmt, 368, 2, false, false, &pre);
                ok &= run_decode_case(ctx, rng, fmt, 368, 8, false, false, &pre);
                ok &= run_decode_case(ctx, rng, fmt, 368, 8, true, false, &pre);
                ok &= run_decode_case(ctx, rng, fmt, 368, 4, true, false, &pre);
                ok &= run_decode_case(ctx, rng, fmt, 400, 1, false, false, &pre);
                if (fmt == kv::Format::seal42 || fmt == kv::Format::seal2) {
                    ok &= run_decode_case(ctx, rng, fmt, 368, 8, false, true);
                    ok &= run_decode_case(ctx, rng, fmt, 368, 8, true, true);
                }
                ok &= run_prefill_case(ctx, rng, fmt, 0, 400, true, &pre);
                ok &= run_prefill_case(ctx, rng, fmt, 517, 153, false, &pre);
                ok &= run_prefill_case(ctx, rng, fmt, 1100, 32, true, &pre);
            } else {
                ok &= run_decode_case(ctx, rng, fmt, 368, 2, false, true);
                ok &= run_decode_case(ctx, rng, fmt, 368, 8, false, true);
                ok &= run_decode_case(ctx, rng, fmt, 368, 8, true, true);
                ok &= run_decode_case(ctx, rng, fmt, 384, 8, false, true);
                ok &= run_decode_case(ctx, rng, fmt, 500, 4, true);
                ok &= run_prefill_case(ctx, rng, fmt, 0, 500, true);
                ok &= run_prefill_case(ctx, rng, fmt, 517, 153, false);
                ok &= run_decode_case(ctx, rng, fmt, 300, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 500, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 1500, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 500, 2, false);
                ok &= run_decode_case(ctx, rng, fmt, 1500, 8, true);
                ok &= run_prefill_case(ctx, rng, fmt, 517, 153, true);
                ok &= run_prefill_case(ctx, rng, fmt, 1200, 160, true);
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
