#include "l0_harness.h"
#include "tq_tables.h"

#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

namespace {

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_drel = attn::k_rel_dim;
constexpr int k_ext = attn::k_rel_extent;
constexpr int k_c = k_hkv * k_d;
constexpr int k_blk = 16;
constexpr int k_cap = 10016;
constexpr int k_r = attn::k_proj_cols_full;

constexpr int k_off_gate = 3072;
constexpr int k_off_rel = 6144;
constexpr int k_off_sink = 6528;
constexpr int k_off_k = 6552;
constexpr int k_off_kdyn = 8600;

constexpr double k_qk_clip = 22.627416997969522;
constexpr double k_rel_clip = 8.0;
constexpr float k_i4_step = 0.3352f;
constexpr float k_rsqrt_d = 0.08838834764831845f;

inline constexpr uint64_t k_sign_lo = math::splitmix64(0x534841444B560001ULL);
inline constexpr uint64_t k_sign_hi = math::splitmix64(0x534841444B560002ULL);

inline constexpr float k_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float fwht_sign(int d) noexcept {
    return (((d < 64 ? k_sign_lo : k_sign_hi) >> (d & 63)) & 1ULL) ? -1.0f : 1.0f;
}

void rot_f32(float* x) noexcept {
    for (int d = 0; d < k_d; ++d) x[d] *= fwht_sign(d);
    for (int h = 1; h < k_d; h <<= 1) {
        for (int i = 0; i < k_d; i += 2 * h) {
            for (int k = i; k < i + h; ++k) {
                const float a = x[k];
                const float b = x[k + h];
                x[k] = a + b;
                x[k + h] = a - b;
            }
        }
    }
}

void fwht_f64(std::vector<double>& y) noexcept {
    for (int h = 1; h < k_d; h <<= 1) {
        for (int i = 0; i < k_d; ++i) {
            if ((i & h) == 0) {
                const double a = y[i];
                const double b = y[i + h];
                y[i] = a + b;
                y[i + h] = a - b;
            }
        }
    }
}

std::vector<double> rot_f64(const double* x) {
    std::vector<double> y(k_d);
    for (int d = 0; d < k_d; ++d) y[d] = x[d] * fwht_sign(d);
    fwht_f64(y);
    return y;
}

enum class Code { i4, i8, f4, tq4, tq3 };

struct LbFmt {
    kv::Format kv;
    const char* name;
    Code k;
    Code v;
};

constexpr LbFmt k_formats[] = {
    {kv::Format::int8, "int8", Code::i8, Code::i8},
    {kv::Format::k8v4, "k8v4", Code::i8, Code::i4},
    {kv::Format::int4, "int4", Code::i4, Code::i4},
    {kv::Format::fp4, "fp4", Code::f4, Code::f4},
    {kv::Format::tq4, "tq4", Code::tq4, Code::tq4},
    {kv::Format::tq3, "tq3", Code::tq3, Code::tq3},
};

using test::tq3_code_of;
using test::tq3_val;
using test::tq4_code_of;
using test::tq4_val;

double bound_of(Code c) noexcept {
    if (c == Code::i8) return 0.015;
    if (c == Code::tq3) return 0.22;
    return 0.15;
}

int ordered_level(Code c, int code) noexcept {
    if (c == Code::tq4) return (code & 8) ? (7 - (code & 7)) : (8 + (code & 7));
    if (c == Code::tq3) return (code & 4) ? (3 - (code & 3)) : (4 + (code & 3));
    return code;
}

int block_bytes_of(kv::Format fmt, bool is_key) noexcept {
    const kv::Spec s = kv::spec(fmt);
    return static_cast<int>(is_key ? s.k_block_bytes : s.v_block_bytes);
}

std::pair<int, uint8_t> code_at(Code c, bool is_key, int j, int d) noexcept {
    if (c == Code::i8) {
        if (is_key) {
            const int ks = d >> 4;
            const int sl = d & 15;
            const int lane = (j & 7) * 4 + ((sl & 7) >> 1);
            const int byte = (lane * 16 + ks * 2 + (j >> 3)) * 4 + (sl & 1) + ((sl >> 3) << 1);
            return {byte, 0xFFu};
        }
        const int dt = d >> 4;
        const int r = d & 15;
        const int lane = (r & 7) * 4 + ((j & 7) >> 1);
        const int byte = (lane * 16 + dt * 2 + (r >> 3)) * 4 + (j & 1) + ((j >> 3) << 1);
        return {byte, 0xFFu};
    }
    if (is_key) {
        const int kk = d >> 5;
        const int t4 = (d & 7) >> 1;
        const int nib = ((d >> 3) & 3) | ((d & 1) << 2);
        const int word = ((j & 7) * 4 + t4) * 8 + kk * 2 + (j >> 3);
        return {4 * word + nib / 2, static_cast<uint8_t>((nib & 1) ? 0xF0u : 0x0Fu)};
    }
    const int dt = d >> 4;
    const int gid = d & 7;
    const int byte = ((gid * 4 + ((j & 7) >> 1)) * 8 + dt) * 4 + (j & 1) * 2 + (j >> 3);
    return {byte, static_cast<uint8_t>((d & 8) ? 0xF0u : 0x0Fu)};
}

int code_of_byte(uint8_t b, uint8_t mask) noexcept {
    return mask == 0xF0u ? (b >> 4) : (mask == 0x0Fu ? (b & 0x0Fu) : b);
}

int tq3_k_scale_off(int j) noexcept { return 768 + 2 * ((j & 7) * 2 + (j >> 3)); }

struct Tq3Addr {
    int lo_off;
    int hi_off;
    int lo_bytes;
    int hi_bytes;
    int lo_shift;
    int hi_bit;
};

Tq3Addr tq3_addr(bool is_key, int j, int d) noexcept {
    if (is_key) {
        const int kk = d >> 5;
        const int t4 = (d & 7) >> 1;
        const int q_idx = (d >> 3) & 3;
        const int is_hi = d & 1;
        return {16 * ((j & 7) * 4 + t4) + 8 * (j >> 3) + 2 * kk,
                512 + 8 * ((j & 7) * 4 + t4) + 4 * (j >> 3),
                2, 4, 8 * (q_idx & 1) + 4 * is_hi + 2 * (q_idx >> 1), 16 * is_hi + 4 * kk + q_idx};
    }
    const int dt = d >> 4;
    const int r = (d >> 3) & 1;
    const int lane = (d & 7) * 4 + ((j & 7) >> 1);
    const int tok = (j & 1) + 2 * (j >> 3);
    return {16 * lane + 4 * tok, 512 + 8 * lane + 2 * tok, 4, 2, 4 * dt + 2 * r, 2 * dt + r};
}

int read_code(Code c, bool is_key, const uint8_t* blk, int j, int d) noexcept {
    if (c == Code::tq3) {
        const Tq3Addr a = tq3_addr(is_key, j, d);
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, blk + a.lo_off, static_cast<std::size_t>(a.lo_bytes));
        std::memcpy(&hi, blk + a.hi_off, static_cast<std::size_t>(a.hi_bytes));
        return static_cast<int>(((lo >> a.lo_shift) & 3u) | (((hi >> a.hi_bit) & 1u) << 2));
    }
    const auto [byte, mask] = code_at(c, is_key, j, d);
    return code_of_byte(blk[byte], mask);
}

void write_code(Code c, bool is_key, uint8_t* blk, int j, int d, int code) noexcept {
    if (c == Code::tq3) {
        const Tq3Addr a = tq3_addr(is_key, j, d);
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, blk + a.lo_off, static_cast<std::size_t>(a.lo_bytes));
        std::memcpy(&hi, blk + a.hi_off, static_cast<std::size_t>(a.hi_bytes));
        lo = (lo & ~(3u << a.lo_shift)) | (static_cast<uint32_t>(code & 3) << a.lo_shift);
        hi = (hi & ~(1u << a.hi_bit)) | (static_cast<uint32_t>((code >> 2) & 1) << a.hi_bit);
        std::memcpy(blk + a.lo_off, &lo, static_cast<std::size_t>(a.lo_bytes));
        std::memcpy(blk + a.hi_off, &hi, static_cast<std::size_t>(a.hi_bytes));
        return;
    }
    const auto [byte, mask] = code_at(c, is_key, j, d);
    const int shift = (mask == 0xF0u) ? 4 : 0;
    blk[byte] = static_cast<uint8_t>((blk[byte] & ~mask) | ((code << shift) & mask));
}

int i4_k_scale_off(int j) noexcept { return k_blk * k_d / 2 + 2 * ((j & 7) * 2 + (j >> 3)); }
int i8_k_scale_off(int j) noexcept { return k_blk * k_d + 4 * (j & 7) + 2 * (j >> 3); }
int i8_v_scale_off(int j) noexcept { return k_blk * k_d + 8 * ((j & 7) >> 1) + 2 * ((j & 1) + 2 * (j >> 3)); }
int f4_k_scale_off(int j, int g) noexcept { return k_blk * k_d / 2 + 16 * (j & 7) + 8 * (j >> 3) + g; }
int f4_v_scale_off(int j, int g) noexcept { return k_blk * k_d / 2 + 32 * ((j & 7) >> 1) + 4 * g + (j & 1) + 2 * (j >> 3); }

float f4_scale_val(uint8_t b) noexcept {
    return f16_to_f32(static_cast<uint16_t>(b << 7)) * (1.0f / 1024.0f);
}

uint8_t f4_scale_of(float amax) noexcept {
    if (!(amax > 0.0f)) return 0;
    const float v = (amax / 6.0f) * 1024.0f;
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    int e = static_cast<int>(u >> 23) - 127;
    uint32_t r = (u & 0x7FFFFFu) >> 20;
    const uint32_t rem = u & 0xFFFFFu;
    r += (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ? 1u : 0u;
    if (r == 8u) {
        r = 0u;
        ++e;
    }
    if (e < -6) return static_cast<uint8_t>(9u << 3);
    if (e > 15) return static_cast<uint8_t>((30u << 3) | 7u);
    return static_cast<uint8_t>((static_cast<uint32_t>(e + 15) << 3) | r);
}

int f4_code_of(float x, float s) noexcept {
    const float ax = std::fabs(x);
    const float t = s > 0.0f ? (ax / s) : 0.0f;
    const int mag = static_cast<int>(t > 0.25f) + static_cast<int>(t >= 0.75f) +
                    static_cast<int>(t > 1.25f) + static_cast<int>(t >= 1.75f) +
                    static_cast<int>(t > 2.5f) + static_cast<int>(t >= 3.5f) +
                    static_cast<int>(t > 5.0f);
    return (std::signbit(x) ? 8 : 0) | mag;
}

int i4_code_of(float x) noexcept {
    const float t = x * (1.0f / k_i4_step);
    int n = static_cast<int>(t >= 0.0f ? t : t - 1.0f) + 8;
    if (t < 0.0f && static_cast<float>(static_cast<int>(t)) == t) n += 1;
    return std::clamp(n, 0, 15);
}

double half_at(const uint8_t* blk, int off) noexcept {
    uint16_t h = 0;
    std::memcpy(&h, blk + off, 2);
    return f16_to_f32(h);
}

double key_at(const LbFmt& f, const uint8_t* blk, int j, int d) noexcept {
    const int n = read_code(f.k, true, blk, j, d);
    switch (f.k) {
        case Code::i4: return half_at(blk, i4_k_scale_off(j)) * (n - 7.5);
        case Code::i8: return half_at(blk, i8_k_scale_off(j)) * (n - 128);
        case Code::tq4: return half_at(blk, i4_k_scale_off(j)) * tq4_val(n);
        case Code::tq3: return half_at(blk, tq3_k_scale_off(j)) * tq3_val(n);
        default: return static_cast<double>(k_e2m1[n]) * f4_scale_val(blk[f4_k_scale_off(j, d >> 4)]);
    }
}

double value_at(const LbFmt& f, const uint8_t* blk, int j, int d) noexcept {
    const int n = read_code(f.v, false, blk, j, d);
    switch (f.v) {
        case Code::i4: return (n - 7.5) * k_i4_step * std::sqrt(128.0);
        case Code::tq4: return tq4_val(n) * std::sqrt(128.0);
        case Code::tq3: return tq3_val(n) * std::sqrt(128.0);
        case Code::i8: {
            const float raw_sc = static_cast<float>(half_at(blk, i8_v_scale_off(j)));
            const float sc = std::min(std::fabs(raw_sc), 2.0f);
            return f16_to_f32(f32_to_f16(static_cast<float>(n - 128) * sc));
        }
        default: return static_cast<double>(k_e2m1[n]) * f4_scale_val(blk[f4_v_scale_off(j, d >> 4)]);
    }
}

std::vector<int> scale_bytes(Code c, bool is_key, int j) {
    if (c == Code::i4 || c == Code::tq4) {
        if (!is_key) return {};
        const int o = i4_k_scale_off(j);
        return {o, o + 1};
    }
    if (c == Code::tq3) {
        if (!is_key) return {};
        const int o = tq3_k_scale_off(j);
        return {o, o + 1};
    }
    if (c == Code::i8) {
        const int o = is_key ? i8_k_scale_off(j) : i8_v_scale_off(j);
        return {o, o + 1};
    }
    std::vector<int> out;
    for (int g = 0; g < 8; ++g) out.push_back(is_key ? f4_k_scale_off(j, g) : f4_v_scale_off(j, g));
    return out;
}

void encode_slot(Code c, bool is_key, const float* row, uint8_t* blk, int j) {
    float x[k_d];
    std::memcpy(x, row, sizeof(x));
    float n2 = 0.0f;
    for (int d = 0; d < k_d; ++d) n2 += x[d] * x[d];
    rot_f32(x);
    auto put = [&](int d, int code) { write_code(c, is_key, blk, j, d, code); };
    if (c == Code::i8) {
        float a = 0.0f;
        for (int d = 0; d < k_d; ++d) a = std::max(a, std::fabs(x[d]));
        const uint16_t s = f32_to_f16(a / 127.0f);
        const float sf = f16_to_f32(s);
        for (int d = 0; d < k_d; ++d) {
            const int q = sf > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(x[d] / sf)), -127, 127) : 0;
            put(d, q + 128);
        }
        std::memcpy(blk + (is_key ? i8_k_scale_off(j) : i8_v_scale_off(j)), &s, 2);
    } else if (c == Code::f4) {
        for (int g = 0; g < 8; ++g) {
            float a = 0.0f;
            for (int d = 16 * g; d < 16 * g + 16; ++d) a = std::max(a, std::fabs(x[d]));
            const uint8_t b = f4_scale_of(a);
            const float sf = f4_scale_val(b);
            for (int d = 16 * g; d < 16 * g + 16; ++d) put(d, f4_code_of(x[d], sf));
            blk[is_key ? f4_k_scale_off(j, g) : f4_v_scale_off(j, g)] = b;
        }
    } else if (!is_key) {
        for (int d = 0; d < k_d; ++d) {
            const float z = x[d] * k_rsqrt_d;
            put(d, c == Code::tq4 ? tq4_code_of(z) : (c == Code::tq3 ? tq3_code_of(z) : i4_code_of(z)));
        }
    } else {
        const float inv = n2 > 0.0f ? 1.0f / std::sqrt(n2) : 0.0f;
        double num = 0.0, den = 0.0;
        for (int d = 0; d < k_d; ++d) {
            const float z = x[d] * inv;
            const int n = c == Code::tq4 ? tq4_code_of(z) : (c == Code::tq3 ? tq3_code_of(z) : i4_code_of(z));
            put(d, n);
            const double val = c == Code::tq4 ? tq4_val(n) : (c == Code::tq3 ? tq3_val(n) : (n - 7.5));
            num += x[d] * val;
            den += val * val;
        }
        const uint16_t s = f32_to_f16(static_cast<float>(num / den));
        std::memcpy(blk + (c == Code::tq3 ? tq3_k_scale_off(j) : i4_k_scale_off(j)), &s, 2);
    }
}

struct Deq {
    std::vector<double> k;
    std::vector<double> v;
};

Deq dequant_cache(const LbFmt& f, const std::vector<uint8_t>& kc, const std::vector<uint8_t>& vc, int rows) {
    Deq q;
    q.k.resize(static_cast<std::size_t>(rows) * k_c);
    q.v.resize(q.k.size());
    const int kb = block_bytes_of(f.kv, true);
    const int vb = block_bytes_of(f.kv, false);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            const uint8_t* kblk = &kc[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * kb];
            const uint8_t* vblk = &vc[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * vb];
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(r) * k_hkv + g) * k_d + d;
                q.k[i] = key_at(f, kblk, r % k_blk, d);
                q.v[i] = value_at(f, vblk, r % k_blk, d);
            }
        }
    }
    return q;
}

void make_cache_rows(Rng& rng, int rows, std::vector<float>& rk, std::vector<float>& rv) {
    rk.resize(static_cast<std::size_t>(rows) * k_c);
    rv.resize(rk.size());
    for (int r = 0; r < rows * k_hkv; ++r) {
        std::vector<double> kv(k_d), vv(k_d);
        const double scale = rng.uniform(0.5, 3.5);
        double ss = 0.0, sv = 0.0;
        for (int d = 0; d < k_d; ++d) {
            kv[d] = rng.normal() * scale;
            ss += kv[d] * kv[d];
            vv[d] = rng.normal();
            sv += vv[d] * vv[d];
        }
        const double fk = std::min(1.0, k_qk_clip / (std::sqrt(ss) + 1e-6));
        const double fv = 1.0 / std::sqrt(sv / k_d + 1e-6);
        for (int d = 0; d < k_d; ++d) {
            rk[static_cast<std::size_t>(r) * k_d + d] = round_bf16_f32(static_cast<float>(kv[d] * fk));
            rv[static_cast<std::size_t>(r) * k_d + d] = round_bf16_f32(static_cast<float>(vv[d] * fv));
        }
    }
}

template <class Bias>
std::vector<double> attend_deq(const Deq& q, const double* qr, int g, int p, double sink, Bias&& bias) {
    std::vector<double> s(p + 1), o(k_d, 0.0);
    double mx = sink;
    for (int j = 0; j <= p; ++j) {
        double d = 0.0;
        for (int e = 0; e < k_d; ++e) d += qr[e] * q.k[(static_cast<std::size_t>(j) * k_hkv + g) * k_d + e];
        s[j] = d / 128.0 / std::sqrt(128.0) + bias(p - j);
        mx = std::max(mx, s[j]);
    }
    double den = std::exp(sink - mx);
    for (int j = 0; j <= p; ++j) {
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < k_d; ++d) o[d] += e * q.v[(static_cast<std::size_t>(j) * k_hkv + g) * k_d + d];
    }
    for (double& x : o) x /= den;
    fwht_f64(o);
    for (int d = 0; d < k_d; ++d) o[d] *= fwht_sign(d) / 128.0;
    return o;
}

bool check_pack(const LbFmt& f, const std::vector<float>& rk, const std::vector<float>& rv,
                int rows, const std::vector<uint8_t>& kc, const std::vector<uint8_t>& vc,
                const Deq& q) {
    const int kb = block_bytes_of(f.kv, true);
    const int vb = block_bytes_of(f.kv, false);
    std::size_t exact_off = 0, loose_off = 0, loose_big = 0, scales_bad = 0;
    double se[2] = {0.0, 0.0}, sr[2] = {0.0, 0.0};
    std::vector<uint8_t> blk(std::max(kb, vb));
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int kv = 0; kv < 2; ++kv) {
                const Code c = kv ? f.v : f.k;
                const int n = kv ? vb : kb;
                const int j = r % k_blk;
                const uint8_t* got = &(kv ? vc : kc)[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * n];
                const float* row = &(kv ? rv : rk)[(static_cast<std::size_t>(r) * k_hkv + g) * k_d];
                std::fill(blk.begin(), blk.end(), uint8_t{0});
                encode_slot(c, kv == 0, row, blk.data(), j);
                const bool loose = ((c == Code::i4 || c == Code::tq4 || c == Code::tq3) && kv == 0);
                std::size_t flips = 0;
                for (int d = 0; d < k_d; ++d) {
                    const int a = read_code(c, kv == 0, got, j, d);
                    const int b = read_code(c, kv == 0, blk.data(), j, d);
                    if (a != b) ++(loose ? flips : exact_off);
                    if (loose && std::abs(ordered_level(c, a) - ordered_level(c, b)) > 1) ++loose_big;
                }
                loose_off += flips;
                if (!loose) {
                    for (int o : scale_bytes(c, kv == 0, j)) {
                        if (got[o] != blk[o]) ++exact_off;
                    }
                } else if (flips == 0) {
                    const int sc_off = (c == Code::tq3) ? tq3_k_scale_off(j) : i4_k_scale_off(j);
                    const double hs = half_at(got, sc_off);
                    const double ws = half_at(blk.data(), sc_off);
                    if (std::fabs(hs - ws) > 2e-3 * std::fabs(ws) + 1e-6) ++scales_bad;
                }
                const auto& deq = kv ? q.v : q.k;
                std::vector<double> x(row, row + k_d);
                const auto y = rot_f64(x.data());
                for (int d = 0; d < k_d; ++d) {
                    const double e = deq[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] - y[d];
                    se[kv] += e * e;
                    sr[kv] += y[d] * y[d];
                }
            }
        }
    }
    const bool codes_ok = (exact_off == 0 && loose_big == 0 && scales_bad == 0 &&
                           loose_off <= static_cast<std::size_t>(rows) * k_hkv * k_d / 500);
    const double ek = std::sqrt(se[0] / sr[0]);
    const double ev = std::sqrt(se[1] / sr[1]);
    const bool ok = codes_ok && ek <= bound_of(f.k) && ev <= bound_of(f.v);
    std::printf("%s %s pack_kv %d rows: exact_off=%zu loose_off=%zu rms_k=%.4f rms_v=%.4f\n",
                ok ? "PASS" : "FAIL", f.name, rows, exact_off, loose_off, ek, ev);
    return ok;
}

bool run_decode_lb(const GpuContext& ctx, Rng& rng, const LbFmt& f, int m, int p0,
                   bool check_packed) {
    std::vector<float> proj(static_cast<std::size_t>(m) * k_r);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < k_r; ++r) {
            double s = 1.0;
            if (r >= k_off_rel && r < k_off_sink) s = 3.0;
            else if (r >= k_off_sink && r < k_off_k) s = 2.0;
            else if (r >= k_off_kdyn) s = 0.3;
            proj[static_cast<std::size_t>(mi) * k_r + r] = round_bf16_f32(static_cast<float>(rng.normal() * s));
        }
    }
    std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    std::vector<float> r_scale = randn(rng, k_hq * k_drel, 0.3, 1.0);
    for (float& v : q_scale) v = round_bf16_f32(v);
    for (float& v : r_scale) v = round_bf16_f32(v);
    const std::vector<float> rel_proj = randn_bf16(rng, k_drel * k_ext, 0.5);
    const std::vector<float> kconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> vconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> ck0 = randn_bf16(rng, 3 * k_c, 1.0);
    const std::vector<float> cv0 = randn_bf16(rng, 3 * k_c, 1.0);

    std::vector<float> rk, rv;
    make_cache_rows(rng, k_cap, rk, rv);
    DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv));
    const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
    DeviceArray<uint8_t> dk(kv::k_bytes(f.kv, k_cap, kv_cfg)),
        dv(kv::v_bytes(f.kv, k_cap, kv_cfg));

    attn::PackKv pk{};
    pk.format = f.kv;
    pk.k = drk.get();
    pk.v = drv.get();
    pk.tokens = k_cap;
    pk.pos0 = 0;
    pk.k_cache = dk.get();
    pk.v_cache = dv.get();
    attn::pack_kv(pk, ctx.stream.get());
    ctx.sync();

    const auto packed_k = check_packed ? dk.download() : std::vector<uint8_t>{};
    const auto packed_v = check_packed ? dv.download() : std::vector<uint8_t>{};

    DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kconv), dvc(vconv),
        dck(ck0), dcv(cv0);
    DeviceArray<int64_t> dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * k_hq * k_d);
    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, 8, k_cap, f.kv);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    auto counters = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode a{};
    a.proj = dproj.get();
    a.m = m;
    a.q_scale = dqs.get();
    a.r_scale = drs.get();
    a.rel_proj = drp.get();
    a.k_conv = dkc.get();
    a.v_conv = dvc.get();
    a.conv_k_state = dck.get();
    a.conv_v_state = dcv.get();
    a.k_cache = dk.get();
    a.v_cache = dv.get();
    a.format = f.kv;
    a.cache_rows = k_cap;
    a.pos = dpos.get();
    a.window = 0;
    a.log_scaling = true;
    a.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    a.out = dout.get();

    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto out_first = dout.download();
    const auto kc = dk.download();
    const auto vc = dv.download();
    const Deq q = dequant_cache(f, kc, vc, p0 + m);
    bool ok = true;
    if (check_packed) ok &= check_pack(f, rk, rv, k_cap, packed_k, packed_v, dequant_cache(f, packed_k, packed_v, k_cap));

    std::vector<double> qr(static_cast<std::size_t>(m) * k_hq * k_d), rl(static_cast<std::size_t>(m) * k_hq * k_ext);
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        const double tau = 1.0 + 0.1 * std::log(std::max((p + 1) / 8192.0, 1.0));
        std::vector<double> qm(k_hq * k_d), rm(k_hq * k_drel);
        for (int i = 0; i < k_hq * k_d; ++i) qm[i] = proj[static_cast<std::size_t>(mi) * k_r + i] * q_scale[i];
        for (int i = 0; i < k_hq * k_drel; ++i) rm[i] = proj[static_cast<std::size_t>(mi) * k_r + k_off_rel + i] * r_scale[i];
        clip_rows(qm, k_hq, k_d, k_qk_clip);
        clip_rows(rm, k_hq, k_drel, k_rel_clip);
        for (double& v : qm) v = rbf(rbf(v) * tau);
        for (double& v : rm) v = rbf(rbf(v) * tau);
        for (int h = 0; h < k_hq; ++h) {
            const auto y = rot_f64(&qm[static_cast<std::size_t>(h) * k_d]);
            for (int d = 0; d < k_d; ++d) {
                qr[(static_cast<std::size_t>(mi) * k_hq + h) * k_d + d] =
                    f16_to_f32(f32_to_f16(static_cast<float>(y[d])));
            }
            for (int d = 0; d < k_ext; ++d) {
                double s = 0.0;
                for (int j = 0; j < k_drel; ++j) {
                    s += rm[static_cast<std::size_t>(h) * k_drel + j] * rbf(rel_proj[static_cast<std::size_t>(j) * k_ext + d]);
                }
                rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] = rbf(s);
            }
        }
    }

    std::vector<double> exact(static_cast<std::size_t>(m) * k_hq * k_d), spec(exact.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int h = 0; h < k_hq; ++h) {
            auto bias = [&](int d) { return d < k_ext ? rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] : 0.0; };
            const double sink = proj[static_cast<std::size_t>(mi) * k_r + k_off_sink + h];
            const auto o = attend_deq(q, &qr[(static_cast<std::size_t>(mi) * k_hq + h) * k_d], h / 3, p0 + mi, sink, bias);
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(mi) * k_hq + h) * k_d + d;
                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(proj[static_cast<std::size_t>(mi) * k_r + k_off_gate + h * k_d + d])));
                exact[i] = o[d] * gate;
                spec[i] = rbf(rbf(o[d]) * gate);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "%s decode p0=%d M=%d", f.name, p0, m);
    ok &= OracleCheck{what, 1.0 / 128.0, 2e-3, 0.05}(bf16_to_f32_vec(out_first), exact, &spec);

    const int kb = block_bytes_of(f.kv, true);
    const int vb = block_bytes_of(f.kv, false);
    const int first = (p0 + m + k_blk - 1) / k_blk;
    std::vector<uint8_t> k2 = kc, v2 = vc;
    for (std::size_t i = static_cast<std::size_t>(first) * k_hkv * kb; i < k2.size(); ++i) k2[i] = static_cast<uint8_t>(rng.next());
    for (std::size_t i = static_cast<std::size_t>(first) * k_hkv * vb; i < v2.size(); ++i) v2[i] = static_cast<uint8_t>(rng.next());
    dk.upload(k2);
    dv.upload(v2);
    dck.upload(ck0);
    dcv.upload(cv0);
    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    ok &= (dout.download() == out_first);
    return ok;
}

bool run_prefill_lb(const GpuContext& ctx, Rng& rng, const LbFmt& f, int pos0, int tokens) {
    const int l_len = pos0 + tokens;
    std::vector<float> rk, rv;
    make_cache_rows(rng, l_len, rk, rv);
    const std::vector<float> qv = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 1.5);
    const std::vector<float> rel = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_ext, 1.0);
    const std::vector<float> pj = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_r, 1.0);

    DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv)), dq(to_bf16(qv)),
        drel(to_bf16(rel)), dpj(to_bf16(pj)), dout(static_cast<std::size_t>(tokens) * k_hq * k_d);
    const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
    DeviceArray<uint8_t> dk(kv::k_bytes(f.kv, l_len, kv_cfg)),
        dv(kv::v_bytes(f.kv, l_len, kv_cfg));
    dk.zero(ctx.stream.get());
    dv.zero(ctx.stream.get());

    kv::CacheView view{};
    view.k[0] = dk.get();
    view.v[0] = dv.get();
    view.capacity_tokens = l_len;
    view.format = f.kv;
    attn::pack_kv(view, 0, drk.get(), drv.get(), tokens + pos0, 0, ctx.stream.get());

    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dk.get();
    pf.v = dv.get();
    pf.format = f.kv;
    pf.kv_len = l_len;
    pf.tokens = tokens;
    pf.pos0 = pos0;
    pf.window = 0;
    pf.rel = drel.get();
    pf.proj = dpj.get();
    pf.proj_ld = k_r;
    pf.out = dout.get();
    attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const Deq q = dequant_cache(f, dk.download(), dv.download(), l_len);
    std::vector<double> exact(static_cast<std::size_t>(tokens) * k_hq * k_d), spec(exact.size());
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < k_hq; ++h) {
            std::vector<double> qd(k_d);
            for (int d = 0; d < k_d; ++d) qd[d] = qv[(static_cast<std::size_t>(t) * k_hq + h) * k_d + d];
            auto qr = rot_f64(qd.data());
            for (double& x : qr) x = f16_to_f32(f32_to_f16(static_cast<float>(x)));
            const auto o = attend_deq(
                q, qr.data(), h / 3, pos0 + t, pj[static_cast<std::size_t>(t) * k_r + k_off_sink + h],
                [&](int d) { return d < k_ext ? static_cast<double>(rel[(static_cast<std::size_t>(t) * k_hq + h) * k_ext + d]) : 0.0; });
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(t) * k_hq + h) * k_d + d;
                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(pj[static_cast<std::size_t>(t) * k_r + k_off_gate + h * k_d + d])));
                exact[i] = o[d] * gate;
                spec[i] = rbf(rbf(o[d]) * gate);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "%s prefill pos0=%d T=%d", f.name, pos0, tokens);
    return OracleCheck{what, 1.0 / 128.0, 2e-3, 0.05}(bf16_download(dout), exact, &spec);
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_attn_lb", [fast] {
        GpuContext ctx;
        Rng rng(4243);
        bool ok = true;

        const std::vector<int> p0s = fast ? std::vector<int>{3000} : std::vector<int>{0, 3000, 9005};
        const std::vector<int> ms = fast ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
        for (const LbFmt& f : k_formats) {
            for (int p0 : p0s) {
                for (int m : ms) {
                    const bool check_packed = (p0 == p0s.front() && m == 1);
                    ok &= run_decode_lb(ctx, rng, f, m, p0, check_packed);
                }
            }
            if (!fast) ok &= run_decode_lb(ctx, rng, f, 3, 4637, false);
            ok &= run_prefill_lb(ctx, rng, f, 0, 77);
            if (!fast) ok &= run_prefill_lb(ctx, rng, f, 1500, 256);
        }

        {
            constexpr int k_mse_rows = 256;
            std::vector<float> rk, rv;
            make_cache_rows(rng, k_mse_rows, rk, rv);
            DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv));
            auto measure_mse = [&](const LbFmt& fmt) {
                const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
                DeviceArray<uint8_t> dk(kv::k_bytes(fmt.kv, k_mse_rows, kv_cfg)),
                    dv(kv::v_bytes(fmt.kv, k_mse_rows, kv_cfg));
                kv::CacheView view{};
                view.k[0] = dk.get();
                view.v[0] = dv.get();
                view.capacity_tokens = k_mse_rows;
                view.format = fmt.kv;
                attn::pack_kv(view, 0, drk.get(), drv.get(), k_mse_rows, 0, ctx.stream.get());
                ctx.sync();
                const Deq q = dequant_cache(fmt, dk.download(), dv.download(), k_mse_rows);
                double sek = 0.0, sev = 0.0, srk = 0.0, srv = 0.0;
                for (int r = 0; r < k_mse_rows; ++r) {
                    for (int g = 0; g < k_hkv; ++g) {
                        const std::size_t base = (static_cast<std::size_t>(r) * k_hkv + g) * k_d;
                        std::vector<double> xk(&rk[base], &rk[base] + k_d);
                        std::vector<double> xv(&rv[base], &rv[base] + k_d);
                        const auto yk = rot_f64(xk.data());
                        const auto yv = rot_f64(xv.data());
                        for (int d = 0; d < k_d; ++d) {
                            const double ek = q.k[base + d] - yk[d];
                            const double ev = q.v[base + d] - yv[d];
                            sek += ek * ek;
                            srk += yk[d] * yk[d];
                            sev += ev * ev;
                            srv += yv[d] * yv[d];
                        }
                    }
                }
                return std::pair<double, double>{sek / srk, sev / srv};
            };
            const auto [i4_k, i4_v] = measure_mse({kv::Format::int4, "int4", Code::i4, Code::i4});
            const auto [tq4_k, tq4_v] = measure_mse({kv::Format::tq4, "tq4", Code::tq4, Code::tq4});
            const bool mse_ok = (tq4_k < i4_k * 0.90) && (tq4_v < i4_v * 0.90);
            std::printf("%s tq4 vs int4 MSE: K %.6f vs %.6f (%+.1f%%), V %.6f vs %.6f (%+.1f%%)\n",
                        mse_ok ? "PASS" : "FAIL", tq4_k, i4_k, (tq4_k / i4_k - 1.0) * 100.0,
                        tq4_v, i4_v, (tq4_v / i4_v - 1.0) * 100.0);
            ok &= mse_ok;
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
