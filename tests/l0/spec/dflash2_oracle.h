#pragma once

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace seppia::spec::dflash2 {

inline float splitmix_uniform(uint64_t seed, int slot) noexcept {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(slot) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

inline std::vector<double> grouped_conv_ref(std::span<const double> x, std::span<const double> delta,
                                            std::span<const double> base, int tokens, int hidden,
                                            int block_size, int taps, int group_size,
                                            int delta_row_stride, int delta_side_offset) {
    SEPPIA_CHECK(tokens >= 0 && hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "spec::dflash2::grouped_conv_ref: invalid shape");
    const int num_groups = hidden / group_size;
    std::vector<double> out(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden),
                            0.0);
    for (int r = 0; r < tokens; ++r) {
        const int pos_in_block = r % block_size;
        const std::size_t d_row =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(delta_row_stride) +
            static_cast<std::size_t>(delta_side_offset);
        for (int c = 0; c < hidden; ++c) {
            const int g = c / group_size;
            double acc = (base[static_cast<std::size_t>(c)] +
                          delta[d_row + static_cast<std::size_t>(g)]) *
                         x[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                           static_cast<std::size_t>(c)];
            for (int t = 1; t < taps; ++t) {
                if (pos_in_block >= t) {
                    const double coef =
                        base[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                             static_cast<std::size_t>(c)] +
                        delta[d_row +
                              static_cast<std::size_t>(t) * static_cast<std::size_t>(num_groups) +
                              static_cast<std::size_t>(g)];
                    acc += coef *
                           x[static_cast<std::size_t>(r - t) * static_cast<std::size_t>(hidden) +
                             static_cast<std::size_t>(c)];
                }
            }
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                static_cast<std::size_t>(c)] = acc;
        }
    }
    return out;
}

inline std::vector<double> block_attention_ref(
    std::span<const double> q, std::span<const double> k_blk, std::span<const double> v_blk,
    std::span<const double> k_ring, std::span<const double> v_ring, int block_size, int q_heads,
    int kv_heads, int head_dim, int64_t prefix_len, int ring_slots, int sliding_window,
    bool is_causal = false) {
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     head_dim > 0 && prefix_len >= 0 && ring_slots > 0,
                 "spec::dflash2::block_attention_ref: invalid shape");
    const int gqa = q_heads / kv_heads;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> out(static_cast<std::size_t>(block_size) * static_cast<std::size_t>(q_dim),
                            0.0);

    for (int qi = 0; qi < block_size; ++qi) {
        const int64_t q_pos = prefix_len + qi;
        int64_t k_min = 0;
        if (sliding_window > 0) {
            k_min = std::max<int64_t>(0, q_pos - static_cast<int64_t>(sliding_window - 1));
        }
        const int64_t ctx_end = std::min(prefix_len, static_cast<int64_t>(ring_slots));
        if (prefix_len > ring_slots) {
            k_min = std::max(k_min, prefix_len - static_cast<int64_t>(ring_slots));
        }
        const int64_t ctx_count = (prefix_len > k_min) ? (prefix_len - k_min) : 0;
        (void)ctx_end;
        const int64_t blk_k =
            is_causal ? static_cast<int64_t>(qi + 1) : static_cast<int64_t>(block_size);
        const int64_t total_k = ctx_count + blk_k;
        std::vector<double> scores(static_cast<std::size_t>(total_k), 0.0);

        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / gqa;
            const std::size_t q_off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int64_t t = 0; t < total_k; ++t) {
                const double* k_ptr = nullptr;
                if (t < ctx_count) {
                    const int64_t slot = (k_min + t) % ring_slots;
                    k_ptr = k_ring.data() +
                            static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                } else {
                    const int64_t bi = t - ctx_count;
                    k_ptr = k_blk.data() +
                            static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                }
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q[q_off + static_cast<std::size_t>(d)] * k_ptr[d];
                }
                const double sc = dot * scale;
                scores[static_cast<std::size_t>(t)] = sc;
                max_s = std::max(max_s, sc);
            }

            double sum_e = 0.0;
            for (int64_t t = 0; t < total_k; ++t) {
                const double e = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
                scores[static_cast<std::size_t>(t)] = e;
                sum_e += e;
            }
            const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;

            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t t = 0; t < total_k; ++t) {
                    const double* v_ptr = nullptr;
                    if (t < ctx_count) {
                        const int64_t slot = (k_min + t) % ring_slots;
                        v_ptr = v_ring.data() +
                                static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                                static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                    } else {
                        const int64_t bi = t - ctx_count;
                        v_ptr = v_blk.data() +
                                static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                                static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                    }
                    acc += scores[static_cast<std::size_t>(t)] * v_ptr[d];
                }
                out[q_off + static_cast<std::size_t>(d)] = acc * inv_sum;
            }
        }
    }
    return out;
}

struct SelectorRefResult {
    std::vector<int32_t> tokens;
    std::vector<double> scores;
};

inline SelectorRefResult selector_walk_ref(std::span<const int32_t> cand_ids,
                                           std::span<const double> unary_logits,
                                           std::span<const double> h_sel,
                                           std::span<const double> pred_codebook,
                                           std::span<const double> succ_codebook,
                                           int32_t anchor_token, int slots, int top_k, int rank,
                                           double post_softcap, double temperature, uint64_t seed) {
    SEPPIA_CHECK(slots > 0 && top_k > 0 && rank > 0, "spec::dflash2::selector_walk_ref: invalid shape");
    SelectorRefResult res{};
    res.tokens.resize(static_cast<std::size_t>(slots));
    res.scores.resize(static_cast<std::size_t>(slots) * static_cast<std::size_t>(top_k));

    int32_t pred_tok = anchor_token;
    std::vector<double> probs(static_cast<std::size_t>(top_k));

    for (int s = 0; s < slots; ++s) {
        const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
        const std::size_t p_off = static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
        const std::size_t c_base = static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k);

        for (int c = 0; c < top_k; ++c) {
            const int32_t cand_tok = cand_ids[c_base + static_cast<std::size_t>(c)];
            const std::size_t k_off =
                static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            double dot = 0.0;
            for (int r = 0; r < rank; ++r) {
                dot += (pred_codebook[p_off + static_cast<std::size_t>(r)] *
                        h_sel[h_off + static_cast<std::size_t>(r)]) *
                       succ_codebook[k_off + static_cast<std::size_t>(r)];
            }
            double score = unary_logits[c_base + static_cast<std::size_t>(c)] + dot;
            if (post_softcap > 0.0) score = post_softcap * std::tanh(score / post_softcap);
            res.scores[c_base + static_cast<std::size_t>(c)] = score;
        }

        int best_idx = 0;
        if (temperature <= 0.0) {
            double best_val = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < top_k; ++c) {
                const double v = res.scores[c_base + static_cast<std::size_t>(c)];
                if (std::isnan(v)) {
                    best_idx = c;
                    break;
                }
                if (c == 0 || v > best_val) {
                    best_val = v;
                    best_idx = c;
                }
            }
        } else {
            double max_s = res.scores[c_base];
            for (int c = 1; c < top_k; ++c) {
                max_s = std::max(max_s, res.scores[c_base + static_cast<std::size_t>(c)]);
            }
            double sum_p = 0.0;
            for (int c = 0; c < top_k; ++c) {
                probs[static_cast<std::size_t>(c)] =
                    std::exp((res.scores[c_base + static_cast<std::size_t>(c)] - max_s) /
                             temperature);
                sum_p += probs[static_cast<std::size_t>(c)];
            }
            const double u = static_cast<double>(splitmix_uniform(seed, s));
            double cum = 0.0;
            best_idx = top_k - 1;
            for (int c = 0; c < top_k; ++c) {
                cum += probs[static_cast<std::size_t>(c)] / sum_p;
                if (u < cum) {
                    best_idx = c;
                    break;
                }
            }
        }
        pred_tok = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
        res.tokens[static_cast<std::size_t>(s)] = pred_tok;
    }
    return res;
}

}
