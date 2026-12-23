#include "models/common/nvfp4_reorder.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/os.h"
#include "kernels/common/iq_grids.h"
#include "kernels/common/quant_blocks.cuh"
#include "models/common/weight_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace seppia::model {
namespace {

void require_divisible(int cols, int qk, const char* what) {
    if (cols <= 0 || (cols % qk) != 0) {
        throw std::invalid_argument(std::string(what) + ": cols=" + std::to_string(cols) +
                                    " must be a positive multiple of " + std::to_string(qk));
    }
}

template <class BlockT>
void dequant_blocks_32(const uint8_t* src, int cols, float* out, const char* what) {
    require_divisible(cols, 32, what);
    const int nb = cols / 32;
    for (int i = 0; i < nb; ++i) {
        const BlockT blk = kernels::load_block_unaligned<BlockT>(src, static_cast<std::size_t>(i));
        kernels::dequant_block(blk, out + std::size_t(i) * 32);
    }
}

template <class BlockT>
void dequant_blocks_64(const uint8_t* src, int cols, float* out, const char* what) {
    require_divisible(cols, 64, what);
    const int nb = cols / 64;
    for (int i = 0; i < nb; ++i) {
        const BlockT blk = kernels::load_block_unaligned<BlockT>(src, static_cast<std::size_t>(i));
        kernels::dequant_block(blk, out + std::size_t(i) * 64);
    }
}

template <class BlockT>
void dequant_blocks_256(const uint8_t* src, int cols, float* out, const char* what) {
    require_divisible(cols, 256, what);
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockT blk = kernels::load_block_unaligned<BlockT>(src, static_cast<std::size_t>(i));
        kernels::dequant_block(blk, out + std::size_t(i) * 256);
    }
}

void dequant_q4_1(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 32, "dequant_q4_1");
    const int nb = cols / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 20;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float m = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* qs = blk + 4;
        float* y = out + std::size_t(i) * 32;
        for (int j = 0; j < 16; ++j) {
            y[j] = static_cast<float>(qs[j] & 0x0Fu) * d + m;
            y[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
    }
}

void dequant_q4_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q4_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 144;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float dmin = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        float* y = out + std::size_t(i) * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0;
            uint8_t m = 0;
            kernels::decode_k4_scale_min(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            kernels::decode_k4_scale_min(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                y[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
            }
            q += 32;
            is += 2;
        }
    }
}

void dequant_q5_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q5_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 176;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float dmin = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        float* y = out + std::size_t(i) * 256;
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0;
            uint8_t m = 0;
            kernels::decode_k4_scale_min(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            kernels::decode_k4_scale_min(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                const int hi = (qh[l] & u1) ? 16 : 0;
                y[j + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + hi) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int hi = (qh[l] & u2) ? 16 : 0;
                y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + hi) - m2;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
}

void dequant_q6_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q6_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const uint8_t* sc = blk + 192;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk + 208));
        float* y = out + std::size_t(i) * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[n + l + 0] = d * static_cast<float>(static_cast<int8_t>(sc[is + 0])) * static_cast<float>(q1);
                y[n + l + 32] = d * static_cast<float>(static_cast<int8_t>(sc[is + 2])) * static_cast<float>(q2);
                y[n + l + 64] = d * static_cast<float>(static_cast<int8_t>(sc[is + 4])) * static_cast<float>(q3);
                y[n + l + 96] = d * static_cast<float>(static_cast<int8_t>(sc[is + 6])) * static_cast<float>(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_iq4_xs(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq4_xs");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 136;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint16_t scales_h = kernels::load_u16_unaligned(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = qs + std::size_t(ib) * 16;
            float* yb = y + std::size_t(ib) * 32;
            for (int j = 0; j < 16; ++j) {
                yb[j] = dl * static_cast<float>(k_iq4nl_values[q[j] & 0x0Fu]);
                yb[j + 16] = dl * static_cast<float>(k_iq4nl_values[q[j] >> 4]);
            }
        }
    }
}

void dequant_nvfp4_ggml(const uint8_t* src, int cols, float* out, float global_scale) {
    require_divisible(cols, k_nvfp4_ggml_block_elems, "dequant_nvfp4_ggml");
    const int nb = cols / k_nvfp4_ggml_block_elems;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(BlockNvfp4Ggml);
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        float* y = out + std::size_t(i) * k_nvfp4_ggml_block_elems;
        for (int sb = 0; sb < 4; ++sb) {
            const float scale = ue4m3_to_f32(d[sb]);
            const uint8_t* q = qs + std::size_t(sb) * 8;
            float* ys = y + std::size_t(sb) * k_nvfp4_subblock_elems;
            for (int j = 0; j < 8; ++j) {
                ys[j] = (k_e2m1_values[q[j] & 0x0Fu] * scale) * global_scale;
                ys[j + 8] = (k_e2m1_values[q[j] >> 4] * scale) * global_scale;
            }
        }
    }
}

inline int iq1_grid_elem(uint32_t g32, int j) noexcept {
    const int shift = 8 * (j & 3) + (j >= 4 ? 4 : 0);
    return static_cast<int>((g32 >> shift) & 0x0Fu) - 1;
}

void dequant_iq1_s(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq1_s");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ1_S);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* qh_bytes = blk + 34;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qh = kernels::load_u16_unaligned(qh_bytes + ib * 2);
            const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1u);
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                     ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
                const uint32_t g32 = kernels::iq_tables::k_iq1s_grid[idx];
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (static_cast<float>(iq1_grid_elem(g32, j)) + delta);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq1_m(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq1_m");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ1_M);
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        uint16_t sc[4];
        for (int k = 0; k < 4; ++k) sc[k] = kernels::load_u16_unaligned(blk + 48 + k * 2);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) |
            (sc[3] & 0xF000u));
        const float d = f16_to_f32(d_bits);
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int sc_shift = 6 * (ib & 1);
            const float dl0 = d * static_cast<float>(2 * ((sc[ib >> 1] >> sc_shift) & 7u) + 1u);
            const float dl1 =
                d * static_cast<float>(2 * ((sc[ib >> 1] >> (sc_shift + 3)) & 7u) + 1u);
            const uint8_t qh0 = qh[2 * ib + 0];
            const uint8_t qh1 = qh[2 * ib + 1];
            const uint32_t idx[4] = {
                static_cast<uint32_t>(qs[4 * ib + 0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
                static_cast<uint32_t>(qs[4 * ib + 1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
                static_cast<uint32_t>(qs[4 * ib + 2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
                static_cast<uint32_t>(qs[4 * ib + 3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
            };
            const float delta[4] = {
                (qh0 & 0x08u) ? -0.125f : 0.125f,
                (qh0 & 0x80u) ? -0.125f : 0.125f,
                (qh1 & 0x08u) ? -0.125f : 0.125f,
                (qh1 & 0x80u) ? -0.125f : 0.125f,
            };
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? dl0 : dl1;
                const uint32_t g32 = kernels::iq_tables::k_iq1s_grid[idx[l]];
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (static_cast<float>(iq1_grid_elem(g32, j)) + delta[l]);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_xxs(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq2_xxs");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ2_XXS);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t a0 = kernels::load_u32_unaligned(qs + ib * 8);
            const uint32_t a1 = kernels::load_u32_unaligned(qs + ib * 8 + 4);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g64 = kernels::iq_tables::k_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = kernels::iq_tables::k_ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    y[j] = db * mag *
                           ((signs & kernels::iq_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_xs(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq2_xs");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ2_XS);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* scales = blk + 66;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(scales[ib] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = kernels::load_u16_unaligned(qs + (4 * ib + l) * 2);
                const uint64_t g64 = kernels::iq_tables::k_iq2xs_grid[q & 511u];
                const uint8_t signs = kernels::iq_tables::k_ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    y[j] = db[l >> 1] * mag *
                           ((signs & kernels::iq_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_s(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq2_s");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ2_S);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* signs_base = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* scales = blk + 74;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(scales[ib] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx =
                    static_cast<uint32_t>(qs[4 * ib + l]) |
                    ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = kernels::iq_tables::k_iq2s_grid[idx];
                const uint8_t s = signs_base[4 * ib + l];
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    y[j] = db[l >> 1] * mag *
                           ((s & kernels::iq_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq3_xxs(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq3_xxs");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ3_XXS);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* sas = blk + 66;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t a = kernels::load_u32_unaligned(sas + ib * 4);
            const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = kernels::iq_tables::k_ksigns_iq2xs[(a >> (7 * l)) & 0x7Fu];
                const uint32_t g1 = kernels::iq_tables::k_iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                const uint32_t g2 = kernels::iq_tables::k_iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    y[j] = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu) *
                           ((signs & kernels::iq_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu) *
                               ((signs & kernels::iq_tables::k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq3_s(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq3_s");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockIQ3_S);
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t sc_nib =
                (ib & 1) ? static_cast<uint32_t>(scales[ib >> 1] >> 4)
                         : static_cast<uint32_t>(scales[ib >> 1] & 0x0Fu);
            const float db = d * static_cast<float>(1u + 2u * sc_nib);
            const uint32_t qhb = qh[ib];
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 =
                    kernels::iq_tables::k_iq3s_grid[qs[8 * ib + 2 * l + 0] |
                                                    ((qhb << (8 - 2 * l)) & 0x100u)];
                const uint32_t g2 =
                    kernels::iq_tables::k_iq3s_grid[qs[8 * ib + 2 * l + 1] |
                                                    ((qhb << (7 - 2 * l)) & 0x100u)];
                const uint8_t s = signs[4 * ib + l];
                for (int j = 0; j < 4; ++j) {
                    y[j] = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu) *
                           ((s & kernels::iq_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu) *
                               ((s & kernels::iq_tables::k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_mxfp8_ggml(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, kernels::k_qk_mxfp8_ggml, "dequant_mxfp8_ggml");
    const int nb = cols / kernels::k_qk_mxfp8_ggml;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(kernels::BlockMXFP8);
        float* y = out + std::size_t(i) * kernels::k_qk_mxfp8_ggml;
        for (int sb = 0; sb < 4; ++sb) {
            const float sc = seppia::ue8m0_to_f32(blk[sb]);
            const uint8_t* q = blk + 4 + sb * 32;
            for (int j = 0; j < 32; ++j) {
                y[sb * 32 + j] = seppia::fp8_e4m3_to_f32(q[j]) * sc;
            }
        }
    }
}

struct MergedNvfp4FactorPair {
    float merged = 0.0f;
    bool rescale_gate = false;
    bool rescale_up = false;
    float gate_ratio = 1.0f;
    float up_ratio = 1.0f;
};

MergedNvfp4FactorPair merge_nvfp4_factor_pair(float gf, float uf, const char* what) {
    if (!std::isfinite(gf) || gf < 0.0f || !std::isfinite(uf) || uf < 0.0f) {
        throw std::invalid_argument(std::string(what) +
                                    ": scale factors must be finite and non-negative");
    }
    const float merged = std::max(gf, uf);
    const bool rescale_gate = merged > 0.0f && gf != merged;
    const bool rescale_up = merged > 0.0f && uf != merged;
    return MergedNvfp4FactorPair{
        .merged = merged,
        .rescale_gate = rescale_gate,
        .rescale_up = rescale_up,
        .gate_ratio = rescale_gate ? (gf / merged) : 1.0f,
        .up_ratio = rescale_up ? (uf / merged) : 1.0f,
    };
}

void rescale_fp8_scales_inplace(uint8_t* scales, std::size_t n, float ratio) noexcept {
    if (ratio == 0.0f) {
        std::memset(scales, 0, n);
        return;
    }
    for (std::size_t j = 0; j < n; ++j) {
        scales[j] = seppia::f32_to_fp8_e4m3(ue4m3_to_f32(scales[j]) * ratio);
    }
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b,
                    std::size_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t a1 = a0 + a_bytes;
    const std::uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

template <class Fn>
void parallel_experts(int experts, Fn&& fn) {
    if (experts < 16) {
        fn(0, experts);
        return;
    }
    const int hw = os::effective_cpu_count();
    const int threads = std::clamp(hw > 0 ? hw : 4, 1, std::min(experts, 8));
    if (threads <= 1) {
        fn(0, experts);
        return;
    }
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(threads - 1));
    try {
        for (int t = 1; t < threads; ++t) {
            const int begin = (experts * t) / threads;
            const int end = (experts * (t + 1)) / threads;
            pool.emplace_back([&, t, begin, end] {
                try {
                    fn(begin, end);
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
        try {
            fn(0, experts / threads);
        } catch (...) {
            errors[0] = std::current_exception();
        }
    } catch (...) {
        for (std::thread& th : pool) {
            if (th.joinable()) th.join();
        }
        throw;
    }
    for (std::thread& th : pool) th.join();
    for (const std::exception_ptr& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

}  // namespace

float ue4m3_to_f32(uint8_t bits) noexcept {
    const uint8_t mag = bits & 0x7Fu;
    return mag == 0x7Fu ? 0.0f : seppia::fp8_e4m3_to_f32(mag);
}

void unpack_mxfp8_ggml_row(const void* src, int cols, uint8_t* out_codes, uint8_t* out_scales) {
    if (!src || !out_codes || !out_scales) {
        throw std::invalid_argument("unpack_mxfp8_ggml_row: null pointer");
    }
    require_divisible(cols, kernels::k_qk_mxfp8_ggml, "unpack_mxfp8_ggml_row");
    const auto* bytes = static_cast<const uint8_t*>(src);
    const int nb = cols / kernels::k_qk_mxfp8_ggml;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = bytes + std::size_t(b) * sizeof(kernels::BlockMXFP8);
        std::memcpy(out_scales + std::size_t(b) * 4u, blk, 4u);
        std::memcpy(out_codes + std::size_t(b) * 128u, blk + 4u, 128u);
    }
}

void reorder_nvfp4_row(const void* ggml_blocks, int cols, uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_blocks || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_row: null pointer");
    }
    require_divisible(cols, k_nvfp4_ggml_block_elems, "reorder_nvfp4_row");
    const auto* src = static_cast<const uint8_t*>(ggml_blocks);
    const int nb = cols / k_nvfp4_ggml_block_elems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + std::size_t(b) * sizeof(BlockNvfp4Ggml);
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        uint8_t* dst_codes = out_codes + std::size_t(b) * 32;
        uint8_t* dst_scales = out_scales + std::size_t(b) * 4;
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t mag = d[sb] & 0x7Fu;
            dst_scales[sb] = (mag == 0x7Fu) ? uint8_t{0} : mag;
            const uint8_t* q = qs + std::size_t(sb) * 8;
            uint8_t* c = dst_codes + std::size_t(sb) * 8;
            for (int i = 0; i < 4; ++i) {
                c[i] = static_cast<uint8_t>((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
                c[4 + i] = static_cast<uint8_t>((q[2 * i] >> 4) | (q[2 * i + 1] & 0xF0u));
            }
        }
    }
}

void reorder_nvfp4_matrix(const void* ggml_data, int rows, int cols, uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_matrix: null pointer");
    }
    if (rows <= 0) throw std::invalid_argument("reorder_nvfp4_matrix: rows must be positive");
    require_divisible(cols, k_nvfp4_ggml_block_elems, "reorder_nvfp4_matrix");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(cols / k_nvfp4_subblock_elems);
    for (int r = 0; r < rows; ++r) {
        reorder_nvfp4_row(src + std::size_t(r) * src_row_bytes, cols,
                          out_codes + std::size_t(r) * code_row_bytes,
                          out_scales + std::size_t(r) * scale_row_bytes);
    }
}

void reorder_nvfp4_gate_up_experts(const void* ggml_data, int experts, int inter, int hidden,
                                   uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_gate_up_experts: null pointer");
    }
    if (experts <= 0 || inter <= 0) {
        throw std::invalid_argument("reorder_nvfp4_gate_up_experts: experts and inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_ggml_block_elems, "reorder_nvfp4_gate_up_experts");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(hidden / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(hidden / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(hidden / k_nvfp4_subblock_elems);
    const std::size_t rows_per_expert = static_cast<std::size_t>(2) * static_cast<std::size_t>(inter);

    parallel_experts(experts, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            const std::size_t expert_row_base = static_cast<std::size_t>(e) * rows_per_expert;
            for (int r = 0; r < inter; ++r) {
                const std::size_t src_gate_row = expert_row_base + static_cast<std::size_t>(r);
                const std::size_t src_up_row = expert_row_base + static_cast<std::size_t>(inter + r);
                const std::size_t dst_gate_row = expert_row_base + static_cast<std::size_t>(2 * r);
                const std::size_t dst_up_row = dst_gate_row + 1;

                reorder_nvfp4_row(src + src_gate_row * src_row_bytes, hidden,
                                  out_codes + dst_gate_row * code_row_bytes,
                                  out_scales + dst_gate_row * scale_row_bytes);
                reorder_nvfp4_row(src + src_up_row * src_row_bytes, hidden,
                                  out_codes + dst_up_row * code_row_bytes,
                                  out_scales + dst_up_row * scale_row_bytes);
            }
        }
    });
}

void reorder_nvfp4_separate_gate_up_experts(const void* gate_ggml,
                                            std::span<const float> gate_factors,
                                            const void* up_ggml,
                                            std::span<const float> up_factors, int experts,
                                            int inter, int hidden, uint8_t* out_codes,
                                            uint8_t* out_scales, std::span<float> out_factors) {
    if (!gate_ggml || !up_ggml || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_separate_gate_up_experts: null pointer");
    }
    if (experts <= 0 || inter <= 0) {
        throw std::invalid_argument(
            "reorder_nvfp4_separate_gate_up_experts: experts and inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_ggml_block_elems, "reorder_nvfp4_separate_gate_up_experts");

    const auto experts_u = static_cast<std::size_t>(experts);
    const auto inter_u = static_cast<std::size_t>(inter);
    if (gate_factors.size() != experts_u || up_factors.size() != experts_u ||
        out_factors.size() != experts_u) {
        throw std::invalid_argument(
            "reorder_nvfp4_separate_gate_up_experts: factor span size mismatch");
    }

    const std::size_t src_row_bytes =
        static_cast<std::size_t>(hidden / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t in_bytes = experts_u * inter_u * src_row_bytes;
    const std::size_t code_row_bytes = static_cast<std::size_t>(hidden / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(hidden / k_nvfp4_subblock_elems);
    const std::size_t rows_per_expert = 2u * inter_u;
    const std::size_t out_code_bytes = experts_u * rows_per_expert * code_row_bytes;
    const std::size_t out_scale_bytes = experts_u * rows_per_expert * scale_row_bytes;
    if (ranges_overlap(out_codes, out_code_bytes, out_scales, out_scale_bytes) ||
        ranges_overlap(out_codes, out_code_bytes, gate_ggml, in_bytes) ||
        ranges_overlap(out_codes, out_code_bytes, up_ggml, in_bytes) ||
        ranges_overlap(out_scales, out_scale_bytes, gate_ggml, in_bytes) ||
        ranges_overlap(out_scales, out_scale_bytes, up_ggml, in_bytes)) {
        throw std::invalid_argument(
            "reorder_nvfp4_separate_gate_up_experts: output buffers must not alias inputs or each other");
    }

    for (std::size_t e = 0; e < experts_u; ++e) {
        (void)merge_nvfp4_factor_pair(gate_factors[e], up_factors[e],
                                      "reorder_nvfp4_separate_gate_up_experts");
    }

    const auto* gate_src = static_cast<const uint8_t*>(gate_ggml);
    const auto* up_src = static_cast<const uint8_t*>(up_ggml);
    parallel_experts(experts, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const MergedNvfp4FactorPair fp = merge_nvfp4_factor_pair(
                gate_factors[eu], up_factors[eu], "reorder_nvfp4_separate_gate_up_experts");
            out_factors[eu] = fp.merged;
            const std::size_t src_exp_row = eu * inter_u;
            const std::size_t dst_exp_row = eu * rows_per_expert;
            for (int r = 0; r < inter; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                const std::size_t dst_gate_row = dst_exp_row + 2u * ru;
                const std::size_t dst_up_row = dst_gate_row + 1u;
                uint8_t* gate_sc_dst = out_scales + dst_gate_row * scale_row_bytes;
                uint8_t* up_sc_dst = out_scales + dst_up_row * scale_row_bytes;

                reorder_nvfp4_row(gate_src + (src_exp_row + ru) * src_row_bytes, hidden,
                                  out_codes + dst_gate_row * code_row_bytes, gate_sc_dst);
                if (fp.rescale_gate) {
                    rescale_fp8_scales_inplace(gate_sc_dst, scale_row_bytes, fp.gate_ratio);
                }
                reorder_nvfp4_row(up_src + (src_exp_row + ru) * src_row_bytes, hidden,
                                  out_codes + dst_up_row * code_row_bytes, up_sc_dst);
                if (fp.rescale_up) {
                    rescale_fp8_scales_inplace(up_sc_dst, scale_row_bytes, fp.up_ratio);
                }
            }
        }
    });
}

std::string gguf_nvfp4_scale_name(std::string_view weight_name) {
    if (!weight_name.ends_with(".weight")) return {};
    std::string out(weight_name.substr(0, weight_name.size() - 7u));
    out += ".scale";
    return out;
}

float read_gguf_nvfp4_dense_scale(const checkpoint::Bundle& bundle, std::string_view weight_name) {
    const std::string sc_name = gguf_nvfp4_scale_name(weight_name);
    if (sc_name.empty() || !bundle.contains(sc_name)) return 1.0f;
    const float s = read_scalar_f32(bundle, sc_name);
    SEPPIA_CHECK(std::isfinite(s) && s > 0.0f,
                 "read_gguf_nvfp4_dense_scale: scale must be finite and > 0 for " + sc_name);
    return s;
}

std::vector<float> read_gguf_nvfp4_expert_scales(const checkpoint::Bundle& bundle,
                                                 std::string_view weight_name, int num_experts,
                                                 bool required) {
    SEPPIA_CHECK(num_experts > 0, "read_gguf_nvfp4_expert_scales: num_experts must be positive");
    const std::string sc_name = gguf_nvfp4_scale_name(weight_name);
    std::vector<float> raw;
    if (!sc_name.empty() && bundle.contains(sc_name)) {
        raw = bundle.read_f32(sc_name);
        const auto experts_u = static_cast<std::size_t>(num_experts);
        if (raw.size() != 1u && raw.size() != experts_u) {
            throw std::runtime_error("read_gguf_nvfp4_expert_scales: NVFP4 scale tensor '" +
                                     sc_name + "' has length " + std::to_string(raw.size()) +
                                     " (expected 1 or " + std::to_string(num_experts) + ")");
        }
    } else if (required) {
        const std::string expect_name =
            sc_name.empty() ? (std::string(weight_name) + ".scale") : sc_name;
        throw std::runtime_error("read_gguf_nvfp4_expert_scales: missing NVFP4 scale tensor '" +
                                 expect_name + "' for '" + std::string(weight_name) + "'");
    }
    std::vector<float> out(static_cast<std::size_t>(num_experts));
    resolve_nvfp4_factors(raw, num_experts, out);
    return out;
}

void reorder_nvfp4_down_experts(const void* ggml_data, int experts, int hidden, int inter,
                                uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_down_experts: null pointer");
    }
    if (experts <= 0 || hidden <= 0) {
        throw std::invalid_argument("reorder_nvfp4_down_experts: experts and hidden must be positive");
    }
    require_divisible(inter, k_nvfp4_ggml_block_elems, "reorder_nvfp4_down_experts");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_exp_bytes =
        static_cast<std::size_t>(hidden) *
        static_cast<std::size_t>(inter / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_exp_bytes = static_cast<std::size_t>(hidden) * (inter / 2);
    const std::size_t scale_exp_bytes =
        static_cast<std::size_t>(hidden) * (inter / k_nvfp4_subblock_elems);

    parallel_experts(experts, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            reorder_nvfp4_matrix(src + static_cast<std::size_t>(e) * src_exp_bytes, hidden, inter,
                                 out_codes + static_cast<std::size_t>(e) * code_exp_bytes,
                                 out_scales + static_cast<std::size_t>(e) * scale_exp_bytes);
        }
    });
}

bool has_modelopt_nvfp4_experts(const checkpoint::Bundle& bundle, std::string_view experts_prefix) {
    const std::string p(experts_prefix);
    const checkpoint::TensorInfo* gw = bundle.find(p + "0.gate_proj.weight");
    const checkpoint::TensorInfo* gs = bundle.find(p + "0.gate_proj.weight_scale");
    const checkpoint::TensorInfo* gs2 = bundle.find(p + "0.gate_proj.weight_scale_2");
    return gw != nullptr && gs != nullptr && gs2 != nullptr &&
           gw->storage == weights::Storage::u8 &&
           gs->storage == weights::Storage::fp8_e4m3 &&
           weights::is_float_storage(gs2->storage);
}

float pack_modelopt_nvfp4_gate_up_expert(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                         float gate_scale_2, const uint8_t* up_codes,
                                         const uint8_t* up_scales, float up_scale_2, int inter,
                                         int hidden, uint8_t* out_codes, uint8_t* out_scales) {
    if (!gate_codes || !gate_scales || !up_codes || !up_scales || !out_codes || !out_scales) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_expert: null pointer");
    }
    if (inter <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_expert: inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_subblock_elems, "pack_modelopt_nvfp4_gate_up_expert");
    const MergedNvfp4FactorPair fp = merge_nvfp4_factor_pair(
        gate_scale_2, up_scale_2, "pack_modelopt_nvfp4_gate_up_expert");

    const std::size_t code_row_bytes = static_cast<std::size_t>(hidden / 2);
    const std::size_t scale_row_bytes =
        static_cast<std::size_t>(hidden / k_nvfp4_subblock_elems);

    for (int r = 0; r < inter; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const std::size_t dst_gate = 2u * ru;
        const std::size_t dst_up = dst_gate + 1u;

        std::memcpy(out_codes + dst_gate * code_row_bytes, gate_codes + ru * code_row_bytes,
                    code_row_bytes);
        std::memcpy(out_codes + dst_up * code_row_bytes, up_codes + ru * code_row_bytes,
                    code_row_bytes);
        uint8_t* gate_sc_dst = out_scales + dst_gate * scale_row_bytes;
        uint8_t* up_sc_dst = out_scales + dst_up * scale_row_bytes;
        std::memcpy(gate_sc_dst, gate_scales + ru * scale_row_bytes, scale_row_bytes);
        if (fp.rescale_gate) {
            rescale_fp8_scales_inplace(gate_sc_dst, scale_row_bytes, fp.gate_ratio);
        }
        std::memcpy(up_sc_dst, up_scales + ru * scale_row_bytes, scale_row_bytes);
        if (fp.rescale_up) {
            rescale_fp8_scales_inplace(up_sc_dst, scale_row_bytes, fp.up_ratio);
        }
    }
    return fp.merged;
}

void pack_modelopt_nvfp4_gate_up_batch(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                       std::span<const float> gate_scale_2,
                                       const uint8_t* up_codes, const uint8_t* up_scales,
                                       std::span<const float> up_scale_2, int count, int inter,
                                       int hidden, uint8_t* out_codes, uint8_t* out_scales,
                                       std::span<float> out_factors) {
    if (count <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: count must be positive");
    }
    const auto n = static_cast<std::size_t>(count);
    if (gate_scale_2.size() != n || up_scale_2.size() != n || out_factors.size() != n) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: scale span size mismatch");
    }
    if (!gate_codes || !gate_scales || !up_codes || !up_scales || !out_codes || !out_scales) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: null pointer");
    }
    if (inter <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_subblock_elems, "pack_modelopt_nvfp4_gate_up_batch");

    const std::size_t exp_code_bytes = static_cast<std::size_t>(inter) * (hidden / 2);
    const std::size_t exp_scale_bytes =
        static_cast<std::size_t>(inter) * (hidden / k_nvfp4_subblock_elems);

    parallel_experts(count, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            out_factors[eu] = pack_modelopt_nvfp4_gate_up_expert(
                gate_codes + eu * exp_code_bytes, gate_scales + eu * exp_scale_bytes,
                gate_scale_2[eu], up_codes + eu * exp_code_bytes, up_scales + eu * exp_scale_bytes,
                up_scale_2[eu], inter, hidden, out_codes + eu * 2u * exp_code_bytes,
                out_scales + eu * 2u * exp_scale_bytes);
        }
    });
}

void resolve_nvfp4_factors(std::span<const float> gguf_scale, int experts, std::span<float> out_factors) {
    if (experts <= 0 || out_factors.size() != static_cast<std::size_t>(experts)) {
        throw std::invalid_argument("resolve_nvfp4_factors: out_factors size must equal experts");
    }
    for (float v : gguf_scale) {
        if (!std::isfinite(v) || v < 0.0f) {
            throw std::runtime_error(
                "resolve_nvfp4_factors: non-finite or negative scale");
        }
    }
    if (gguf_scale.empty()) {
        std::fill(out_factors.begin(), out_factors.end(), 1.0f);
    } else if (gguf_scale.size() == 1) {
        std::fill(out_factors.begin(), out_factors.end(), gguf_scale[0]);
    } else if (gguf_scale.size() == static_cast<std::size_t>(experts)) {
        std::copy(gguf_scale.begin(), gguf_scale.end(), out_factors.begin());
    } else {
        throw std::invalid_argument("resolve_nvfp4_factors: unexpected GGUF scale length");
    }
}

void dequant_row_f32(weights::Storage type, const void* src, int cols, float* out, float global_scale) {
    if (!src || !out) {
        throw std::invalid_argument("dequant_row_f32: null pointer");
    }
    const auto* bytes = static_cast<const uint8_t*>(src);
    switch (type) {
        case weights::Storage::q4_0:
            dequant_blocks_32<kernels::BlockQ4_0>(bytes, cols, out, "dequant_q4_0");
            return;
        case weights::Storage::q4_1:
            dequant_q4_1(bytes, cols, out);
            return;
        case weights::Storage::q5_0:
            dequant_blocks_32<kernels::BlockQ5_0>(bytes, cols, out, "dequant_q5_0");
            return;
        case weights::Storage::q5_1:
            dequant_blocks_32<kernels::BlockQ5_1>(bytes, cols, out, "dequant_q5_1");
            return;
        case weights::Storage::q8_0:
            dequant_blocks_32<kernels::BlockQ8_0>(bytes, cols, out, "dequant_q8_0");
            return;
        case weights::Storage::q2_0:
            dequant_blocks_64<kernels::BlockQ2_0>(bytes, cols, out, "dequant_q2_0");
            return;
        case weights::Storage::q2_k:
            dequant_blocks_256<kernels::BlockQ2_K>(bytes, cols, out, "dequant_q2_k");
            return;
        case weights::Storage::q3_k:
            dequant_blocks_256<kernels::BlockQ3_K>(bytes, cols, out, "dequant_q3_k");
            return;
        case weights::Storage::q4_k:
            dequant_q4_k(bytes, cols, out);
            return;
        case weights::Storage::q5_k:
            dequant_q5_k(bytes, cols, out);
            return;
        case weights::Storage::q6_k:
            dequant_q6_k(bytes, cols, out);
            return;
        case weights::Storage::iq1_s:
            dequant_iq1_s(bytes, cols, out);
            return;
        case weights::Storage::iq1_m:
            dequant_iq1_m(bytes, cols, out);
            return;
        case weights::Storage::iq2_xxs:
            dequant_iq2_xxs(bytes, cols, out);
            return;
        case weights::Storage::iq2_xs:
            dequant_iq2_xs(bytes, cols, out);
            return;
        case weights::Storage::iq2_s:
            dequant_iq2_s(bytes, cols, out);
            return;
        case weights::Storage::iq3_xxs:
            dequant_iq3_xxs(bytes, cols, out);
            return;
        case weights::Storage::iq3_s:
            dequant_iq3_s(bytes, cols, out);
            return;
        case weights::Storage::iq4_nl:
            dequant_blocks_32<kernels::BlockIQ4_NL>(bytes, cols, out, "dequant_iq4_nl");
            return;
        case weights::Storage::iq4_xs:
            dequant_iq4_xs(bytes, cols, out);
            return;
        case weights::Storage::mxfp4:
            dequant_blocks_32<kernels::BlockMXFP4>(bytes, cols, out, "dequant_mxfp4");
            return;
        case weights::Storage::nvfp4_ggml:
            dequant_nvfp4_ggml(bytes, cols, out, global_scale);
            return;
        case weights::Storage::mxfp8_ggml:
            dequant_mxfp8_ggml(bytes, cols, out);
            return;
        default:
            throw std::invalid_argument("dequant_row_f32: unsupported quantized storage type");
    }
}

void dequant_nvfp4_native_row_f32(const uint8_t* codes, const uint8_t* scales, int cols, float* out,
                                  float global_scale) {
    if (!codes || !scales || !out) {
        throw std::invalid_argument("dequant_nvfp4_native_row_f32: null pointer");
    }
    require_divisible(cols, k_nvfp4_subblock_elems, "dequant_nvfp4_native_row_f32");
    const int blocks = cols / k_nvfp4_subblock_elems;
    for (int b = 0; b < blocks; ++b) {
        const float scale = seppia::fp8_e4m3_to_f32(scales[b]);
        const uint8_t* c = codes + std::size_t(b) * 8;
        float* y = out + std::size_t(b) * k_nvfp4_subblock_elems;
        for (int i = 0; i < 8; ++i) {
            y[2 * i] = (k_e2m1_values[c[i] & 0x0Fu] * scale) * global_scale;
            y[2 * i + 1] = (k_e2m1_values[c[i] >> 4] * scale) * global_scale;
        }
    }
}

namespace {

constexpr bool is_scalar_fp8_storage(weights::Storage type) noexcept {
    return type == weights::Storage::fp8_e4m3 || type == weights::Storage::fp8_e5m2 ||
           type == weights::Storage::fp8_e8m0;
}

constexpr bool supports_dequant_row_f32(weights::Storage type) noexcept {
    switch (type) {
        case weights::Storage::q4_0:
        case weights::Storage::q4_1:
        case weights::Storage::q5_0:
        case weights::Storage::q5_1:
        case weights::Storage::q8_0:
        case weights::Storage::q2_0:
        case weights::Storage::q2_k:
        case weights::Storage::q3_k:
        case weights::Storage::q4_k:
        case weights::Storage::q5_k:
        case weights::Storage::q6_k:
        case weights::Storage::iq1_s:
        case weights::Storage::iq1_m:
        case weights::Storage::iq2_xxs:
        case weights::Storage::iq2_xs:
        case weights::Storage::iq2_s:
        case weights::Storage::iq3_xxs:
        case weights::Storage::iq3_s:
        case weights::Storage::iq4_nl:
        case weights::Storage::iq4_xs:
        case weights::Storage::mxfp4:
        case weights::Storage::nvfp4_ggml:
        case weights::Storage::mxfp8_ggml:
            return true;
        default:
            return false;
    }
}

}  // namespace

std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   const checkpoint::TensorInfo& info,
                                   float global_scale) {
    if (weights::is_float_storage(info.storage) ||
        (info.source_container == weights::Container::safetensors &&
         is_scalar_fp8_storage(info.storage))) {
        return bundle.read_f32(info.name);
    }

    if (is_scalar_fp8_storage(info.storage)) {
        const std::size_t numel = info.numel();
        std::vector<std::byte> owned;
        const std::byte* src = info.data;
        if (src == nullptr && info.bytes > 0) {
            owned.resize(info.bytes);
            bundle.read_bytes(info.name, owned.data(), owned.size());
            src = owned.data();
        }
        return seppia::decode_scalar_f32(info.storage, src, info.bytes, numel,
                                         "read_tensor_f32: " + info.name, true);
    }

    if (!supports_dequant_row_f32(info.storage)) {
        throw std::runtime_error("read_tensor_f32: unsupported storage for " + info.name);
    }
    if (info.shape.empty()) {
        throw std::runtime_error("read_tensor_f32: quantized tensor has empty shape: " + info.name);
    }
    const bool is_gguf = (info.source_container == weights::Container::gguf);
    const int64_t raw_cols = is_gguf ? info.shape.front() : info.shape.back();
    if (raw_cols <= 0 || raw_cols > std::numeric_limits<int>::max()) {
        throw std::runtime_error("read_tensor_f32: invalid quantized row width for " + info.name);
    }
    const std::size_t cols = static_cast<std::size_t>(raw_cols);
    std::size_t rows = 1;
    const std::size_t dim_begin = is_gguf ? 1u : 0u;
    const std::size_t dim_end = is_gguf ? info.shape.size() : (info.shape.size() - 1u);
    for (std::size_t d = dim_begin; d < dim_end; ++d) {
        const int64_t dim = info.shape[d];
        if (dim <= 0 ||
            rows > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim)) {
            throw std::runtime_error("read_tensor_f32: invalid quantized row count for " + info.name);
        }
        rows *= static_cast<std::size_t>(dim);
    }
    const auto row_bytes = weights::storage_bytes(info.storage, cols, 1);
    const auto total_bytes = weights::storage_bytes(info.storage, cols, rows);
    if (!row_bytes.has_value() || !total_bytes.has_value() || info.bytes != *total_bytes) {
        throw std::runtime_error("read_tensor_f32: quantized byte size mismatch for " + info.name);
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::overflow_error("read_tensor_f32: element count overflow for " + info.name);
    }

    std::vector<std::byte> owned;
    const std::byte* src = info.data;
    if (src == nullptr && info.bytes > 0) {
        owned.resize(info.bytes);
        bundle.read_bytes(info.name, owned.data(), owned.size());
        src = owned.data();
    }

    std::vector<float> out(rows * cols);
    const int cols_i = static_cast<int>(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        dequant_row_f32(info.storage, src + r * *row_bytes, cols_i, out.data() + r * cols,
                        global_scale);
    }
    return out;
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   std::string_view name,
                                   float global_scale) {
    return read_tensor_f32(bundle, bundle.require(name), global_scale);
}

std::vector<float> read_norm_f32(const checkpoint::Bundle& bundle, std::string_view name,
                                 std::size_t count, bool add_one) {
    const auto& t = bundle.require(name);
    SEPPIA_CHECK(count == 0 || count == t.numel(), "norm shape mismatch for " + t.name);
    auto vals = read_tensor_f32(bundle, t);
    if (add_one) {
        for (auto& v : vals) v += 1.0f;
    }
    return vals;
}

}  // namespace seppia::model
