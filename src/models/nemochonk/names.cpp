#include "models/nemochonk/names.h"
#include <charconv>
#include <stdexcept>
#include "core/checked.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/nemochonk/arch.h"
#include "weights/tile_layout.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

bool parse_prefix_index(std::string_view s, std::string_view prefix, int& out_idx,
                        std::string_view& out_rest) noexcept {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    const std::size_t dot = s.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int val = -1;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + dot, val);
    if (ec != std::errc{} || ptr != s.data() + dot || val < 0) return false;
    out_idx = val;
    out_rest = s.substr(dot + 1);
    return true;
}

std::string map_block_rest(int bid, std::string_view rest, bool is_mtp, bool& is_scale,
                           int& expert_idx) {
    is_scale = false;
    expert_idx = -1;
    const std::string pfx = is_mtp ? "mtp.blk.0." : ("blk." + std::to_string(bid) + ".");

    std::string_view base = rest;
    std::string_view exl3_suf;
    if (base.ends_with(".qscale_weight")) {
        is_scale = true;
        base.remove_suffix(std::string_view(".qscale_weight").size());
    } else if (base.ends_with(".weight_scale")) {
        is_scale = true;
        base.remove_suffix(std::string_view(".weight_scale").size());
    } else {
        for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
            if (base.ends_with(suf)) {
                exl3_suf = suf;
                base.remove_suffix(suf.size());
                break;
            }
        }
    }

    auto map_exact = [&](std::string_view src, std::string_view dst) -> std::optional<std::string> {
        if (rest == src) return pfx + std::string(dst);
        return std::nullopt;
    };

    if (auto m = map_exact("attention_connection.reader.read_logit", "hc_attn_read.weight"))
        return *m;
    if (auto m = map_exact("attention_connection.writer.write_logit", "hc_attn_write.weight"))
        return *m;
    if (auto m = map_exact("attention_connection.writer.discount.retention_logit",
                           "hc_attn_mix.weight"))
        return *m;
    if (auto m = map_exact("ffn_connection.reader.read_logit", "hc_ffn_read.weight")) return *m;
    if (auto m = map_exact("ffn_connection.writer.write_logit", "hc_ffn_write.weight")) return *m;
    if (auto m = map_exact("ffn_connection.writer.discount.retention_logit", "hc_ffn_mix.weight"))
        return *m;
    if (auto m = map_exact("shortcut_moe_reader.read_logit", "hc_moe_read.weight")) return *m;

    if (auto m = map_exact("attention_norm.weight", "attn_norm.weight")) return *m;
    if (auto m = map_exact("ffn_norm.weight", "ffn_norm.weight")) return *m;
    if (auto m = map_exact("shortcut_moe_pre_norm.weight", "ffn_pre_exp_norm.weight")) return *m;
    if (auto m = map_exact("routed_expert_norm.weight", "ffn_routed_norm.weight")) return *m;

    if (auto m = map_exact("attention.decay.A_log", "ssm_a.weight")) return *m;
    if (auto m = map_exact("attention.decay.dt_bias", "ssm_dt.bias")) return *m;
    if (auto m = map_exact("attention.o_norm.weight", "ssm_norm.weight")) return *m;
    if (auto m = map_exact("attention.q_conv1d.weight", "ssm_q_conv1d.weight")) return *m;
    if (auto m = map_exact("attention.k_conv1d.weight", "ssm_k_conv1d.weight")) return *m;
    if (auto m = map_exact("attention.v_conv1d.weight", "ssm_v_conv1d.weight")) return *m;

    if (auto m = map_exact("attention.indexer.q_input_norm.weight", "indexer.q_norm.weight"))
        return *m;
    if (auto m = map_exact("attention.indexer.q_input_norm.bias", "indexer.q_norm.bias"))
        return *m;
    if (auto m = map_exact("attention.indexer.k_norm.weight", "indexer.k_norm.weight")) return *m;
    if (auto m = map_exact("attention.indexer.k_norm.bias", "indexer.k_norm.bias")) return *m;

    if (auto m = map_exact("router_biases", "exp_probs_b.bias")) return *m;

    auto map_linear = [&](std::string_view src_base,
                          std::string_view dst_base) -> std::optional<std::string> {
        if (!exl3_suf.empty()) {
            if (base == src_base) return pfx + std::string(dst_base) + std::string(exl3_suf);
            return std::nullopt;
        }
        if (is_scale) {
            if (base == src_base) return pfx + std::string(dst_base) + ".qscale";
            return std::nullopt;
        }
        if (rest == std::string(src_base) + ".weight") {
            return pfx + std::string(dst_base) + ".weight";
        }
        return std::nullopt;
    };

    if (auto m = map_linear("attention.wq", "attn_q")) return *m;
    if (auto m = map_linear("attention.wk", "attn_k")) return *m;
    if (auto m = map_linear("attention.wv", "attn_v")) return *m;
    if (auto m = map_linear("attention.wo", "attn_output")) return *m;
    if (auto m = map_linear("attention.wo_gate", "attn_gate")) return *m;
    if (auto m = map_linear("attention.w_decay", "ssm_alpha")) return *m;
    if (auto m = map_linear("attention.w_beta", "ssm_beta")) return *m;

    if (auto m = map_linear("attention.indexer.wq_b", "indexer.attn_q_b")) return *m;
    if (auto m = map_linear("attention.indexer.wk", "indexer.attn_k")) return *m;
    if (auto m = map_linear("attention.indexer.weights_proj", "indexer.proj")) return *m;

    if (auto m = map_linear("ffn.ffn.w1", "ffn_up")) return *m;
    if (auto m = map_linear("ffn.ffn.w2", "ffn_down")) return *m;
    if (auto m = map_linear("feed_forward.w1", "ffn_up")) return *m;
    if (auto m = map_linear("feed_forward.w2", "ffn_down")) return *m;
    if (auto m = map_linear("gate", "ffn_gate_inp")) return *m;
    if (auto m = map_linear("routed_expert_down_proj", "ffn_latent_down")) return *m;
    if (auto m = map_linear("routed_expert_up_proj", "ffn_latent_up")) return *m;
    if (auto m = map_linear("shared_experts.w1", "ffn_up_shexp")) return *m;
    if (auto m = map_linear("shared_experts.w2", "ffn_down_shexp")) return *m;

    int eidx = -1;
    std::string_view erest;
    if (parse_prefix_index(rest, "experts.", eidx, erest)) {
        expert_idx = eidx;
        if (erest == "w1.weight") return pfx + "experts." + std::to_string(eidx) + ".w1.weight";
        if (erest == "w1.weight_scale") {
            is_scale = true;
            return pfx + "experts." + std::to_string(eidx) + ".w1.weight_scale";
        }
        if (erest == "w2.weight") return pfx + "experts." + std::to_string(eidx) + ".w2.weight";
        if (erest == "w2.weight_scale") {
            is_scale = true;
            return pfx + "experts." + std::to_string(eidx) + ".w2.weight_scale";
        }
        for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
            if (erest == std::string("w1") + std::string(suf)) {
                return pfx + "experts." + std::to_string(eidx) + ".w1" + std::string(suf);
            }
            if (erest == std::string("w2") + std::string(suf)) {
                return pfx + "experts." + std::to_string(eidx) + ".w2" + std::string(suf);
            }
        }
    }

    return {};
}

}  // namespace

bool is_ignored_safetensors_key(std::string_view key) noexcept {
    return key.ends_with(".qscale_act") ||
           key.find(".image_tokens_fake_quantizer") != std::string_view::npos;
}

bool is_bf16_excluded_from_mxfp8(std::string_view canonical_key, bool is_gdp_block,
                                 bool gdp_layer_lacks_gate_scales) noexcept {
    if (canonical_key == "token_embd.weight" || canonical_key == "output.weight") return true;
    if (canonical_key.find("ffn_latent_down") != std::string_view::npos ||
        canonical_key.find("ffn_latent_up") != std::string_view::npos) {
        return true;
    }
    if (canonical_key.find("indexer.attn_k") != std::string_view::npos ||
        canonical_key.find("indexer.proj") != std::string_view::npos) {
        return true;
    }
    if (canonical_key.find("ffn_gate_inp") != std::string_view::npos) return true;
    if (canonical_key.find("conv1d") != std::string_view::npos) return true;
    if (is_gdp_block && gdp_layer_lacks_gate_scales) {
        if (canonical_key.find("attn_q") != std::string_view::npos ||
            canonical_key.find("attn_k") != std::string_view::npos ||
            canonical_key.find("attn_v") != std::string_view::npos ||
            canonical_key.find("attn_output") != std::string_view::npos ||
            canonical_key.find("attn_gate") != std::string_view::npos ||
            canonical_key.find("ssm_alpha") != std::string_view::npos ||
            canonical_key.find("ssm_beta") != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

std::optional<MappedKey> map_safetensors_key(std::string_view key, const Schedule& sched) {
    if (is_ignored_safetensors_key(key)) {
        return MappedKey{.canonical = {}, .is_ignored = true};
    }

    if (key == "tok_embeddings.weight" || key == "mm_embeddings.tok_embeddings.weight") {
        return MappedKey{.canonical = "token_embd.weight"};
    }
    if (key == "output.weight") {
        return MappedKey{.canonical = "output.weight"};
    }
    if (key == "output.qscale_weight") {
        return MappedKey{.canonical = "output.qscale", .is_scale = true};
    }
    for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
        if (key == std::string("output") + std::string(suf)) {
            return MappedKey{.canonical = "output" + std::string(suf)};
        }
        if (key == std::string("mtp_linear") + std::string(suf)) {
            return MappedKey{.canonical = "mtp.eh_proj" + std::string(suf), .is_mtp = true};
        }
    }
    if (key == "norm.weight") {
        return MappedKey{.canonical = "output_norm.weight"};
    }
    if (key == "wide_residual_readout.read_logit") {
        return MappedKey{.canonical = "hc_head_read.weight"};
    }

    if (key == "mtp_linear.weight") {
        return MappedKey{.canonical = "mtp.eh_proj.weight", .is_mtp = true};
    }
    if (key == "mtp_linear.qscale_weight") {
        return MappedKey{.canonical = "mtp.eh_proj.qscale", .is_scale = true, .is_mtp = true};
    }
    if (key == "mtp_norm_e.weight") {
        return MappedKey{.canonical = "mtp.enorm.weight", .is_mtp = true};
    }
    if (key == "mtp_norm_h.weight") {
        return MappedKey{.canonical = "mtp.hnorm.weight", .is_mtp = true};
    }
    if (key == "mtp_norm.weight") {
        return MappedKey{.canonical = "mtp.shared_head_norm.weight", .is_mtp = true};
    }

    if (key.starts_with("mtp_layers.0.")) {
        const std::string_view rest = key.substr(std::string_view("mtp_layers.0.").size());
        bool is_scale = false;
        int eidx = -1;
        std::string mapped = map_block_rest(0, rest, true, is_scale, eidx);
        if (mapped.empty()) return std::nullopt;
        return MappedKey{
            .canonical = std::move(mapped),
            .is_scale = is_scale,
            .is_mtp = true,
            .block_idx = 0,
            .expert_idx = eidx,
        };
    }

    std::string_view vis = key;
    if (vis.starts_with("mm_embeddings.")) {
        vis.remove_prefix(std::string_view("mm_embeddings.").size());
    }
    if (vis == "vision_language_adapter.w_in.weight" ||
        vis == "vision_language_projection.0.weight") {
        return MappedKey{.canonical = "vision.adapter.w_in.weight", .is_vision = true};
    }
    if (vis == "vision_language_adapter.w_out.weight" ||
        vis == "vision_language_projection.2.weight") {
        return MappedKey{.canonical = "vision.adapter.w_out.weight", .is_vision = true};
    }
    if (vis == "pre_mm_projector_norm.weight") {
        return MappedKey{.canonical = "vision.pre_mm_norm.weight", .is_vision = true};
    }
    if (vis == "patch_merger.merging_layer.weight") {
        return MappedKey{.canonical = "vision.patch_merge.weight", .is_vision = true};
    }
    if (vis.starts_with("vision_encoder.")) {
        return MappedKey{
            .canonical = "vision." + std::string(vis),
            .is_vision = true,
        };
    }

    int sublayer = -1;
    std::string_view rest;
    if (parse_prefix_index(key, "layers.", sublayer, rest)) {
        if (sublayer < 0 || static_cast<std::size_t>(sublayer) >= sched.sublayer_to_block.size()) {
            throw std::invalid_argument("nemochonk: sublayer index out of range in key '" +
                                        std::string(key) + "'");
        }
        const int bid = sched.sublayer_to_block[static_cast<std::size_t>(sublayer)];
        bool is_scale = false;
        int eidx = -1;
        std::string mapped = map_block_rest(bid, rest, false, is_scale, eidx);
        if (mapped.empty()) return std::nullopt;
        return MappedKey{
            .canonical = std::move(mapped),
            .is_scale = is_scale,
            .block_idx = bid,
            .expert_idx = eidx,
        };
    }

    return std::nullopt;
}

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    const std::vector<std::string_view>& keys, const Schedule& sched) {
    std::unordered_map<std::string, std::string> out;
    out.reserve(keys.size());
    for (std::string_view k : keys) {
        const auto mapped = map_safetensors_key(k, sched);
        if (!mapped.has_value() || mapped->is_ignored) continue;
        const auto [it, inserted] = out.emplace(mapped->canonical, std::string(k));
        if (!inserted) {
            throw std::invalid_argument("nemochonk: duplicate mapped tensor key '" +
                                        mapped->canonical + "' from '" + it->second + "' and '" +
                                        std::string(k) + "'");
        }
    }
    return out;
}

std::string gguf_block_key(int block_idx, std::string_view suffix) {
    return "blk." + std::to_string(block_idx) + "." + std::string(suffix);
}

bool is_mtp_key(std::string_view key, int trunk_blocks) noexcept {
    if (key.starts_with("mtp_") || key.starts_with("mtp.")) return true;
    if (key.find(".nextn.") != std::string_view::npos) return true;
    if (trunk_blocks >= 0) {
        int b = -1;
        std::string_view rest;
        if (parse_prefix_index(key, "blk.", b, rest) && b >= trunk_blocks) return true;
    }
    return false;
}

bool is_vision_key(std::string_view key) noexcept {
    return key.starts_with("vision_encoder.") || key.starts_with("mm_embeddings.vision_encoder.") ||
           key.starts_with("mm_embeddings.patch_merger.") ||
           key.starts_with("mm_embeddings.pre_mm_projector_norm.") ||
           key.starts_with("patch_merger.") || key.starts_with("pre_mm_projector_norm.") ||
           key.starts_with("vision_language_adapter.") ||
           key.starts_with("vision_language_projection.") || key.starts_with("v.") ||
           key.starts_with("mm.");
}

}  // namespace seppia::models::nemochonk

namespace seppia::models::nemochonk {
namespace {

template <class T>
void reorder_updates_impl(const T* src, T* dst, int n_heads, int num_updates, int head_dim,
                          int cols) {
    if (n_heads <= 0 || num_updates <= 0 || head_dim <= 0 || cols <= 0 || src == nullptr ||
        dst == nullptr) {
        throw std::invalid_argument("nemochonk: invalid reorder_updates dimensions");
    }
    const std::size_t row_elems = checked_mul_bytes(static_cast<std::size_t>(head_dim),
                                                    static_cast<std::size_t>(cols),
                                                    "reorder_updates row");
    for (int h = 0; h < n_heads; ++h) {
        for (int u = 0; u < num_updates; ++u) {
            const std::size_t src_off =
                (static_cast<std::size_t>(h) * static_cast<std::size_t>(num_updates) +
                 static_cast<std::size_t>(u)) *
                row_elems;
            const std::size_t dst_off =
                (static_cast<std::size_t>(u) * static_cast<std::size_t>(n_heads) +
                 static_cast<std::size_t>(h)) *
                row_elems;
            std::memcpy(dst + dst_off, src + src_off, row_elems * sizeof(T));
        }
    }
}

uint8_t validate_qat_scale_e8m0(float s) {
    const uint32_t bits = std::bit_cast<uint32_t>(s);
    const uint32_t exp = bits >> 23;
    if ((bits & 0x807FFFFFu) != 0u || exp < 1u || exp > 254u) {
        throw std::invalid_argument(
            "nemochonk: QAT qscale_weight must be a positive normal power of two");
    }
    return static_cast<uint8_t>(exp);
}

constexpr int k_q6_k_block_elems = 256;
constexpr std::size_t k_q6_k_block_bytes = 210;
constexpr int k_q8_0_blocks_per_q6_k = 8;
constexpr std::size_t k_q8_0_block_bytes = 34;
constexpr float k_f16_max = 65504.0f;

void quantize_q6_k_block(const float x[k_q6_k_block_elems], uint8_t* dst) {
    float sub_scales[16];
    float max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* const sub = x + ib * 16;
        float max_val = 0.0f;
        float max_abs = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const float v = sub[k];
            if (!std::isfinite(v)) {
                throw std::invalid_argument("nemochonk: non-finite weight in Q6_K quantization");
            }
            const float a = std::fabs(v);
            if (a > max_abs) {
                max_abs = a;
                max_val = v;
            }
        }
        if (max_abs < 1e-30f) {
            sub_scales[ib] = 0.0f;
            continue;
        }
        float s = -max_val / 32.0f;
        const float inv_s = 1.0f / s;
        float sum_lx = 0.0f;
        float sum_l2 = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const int l = std::clamp(static_cast<int>(std::lrint(sub[k] * inv_s)), -32, 31);
            sum_lx += sub[k] * static_cast<float>(l);
            sum_l2 += static_cast<float>(l * l);
        }
        if (sum_l2 > 0.0f) s = sum_lx / sum_l2;
        sub_scales[ib] = s;
        max_abs_scale = std::max(max_abs_scale, std::fabs(s));
    }

    if (max_abs_scale < 1e-30f) {
        std::memset(dst, 0, k_q6_k_block_bytes);
        return;
    }

    const uint16_t d_f16 = seppia::f32_to_f16(std::min(max_abs_scale / 127.0f, k_f16_max));
    const float d = seppia::f16_to_f32(d_f16);
    if (!std::isfinite(d) || d == 0.0f) {
        std::memset(dst, 0, k_q6_k_block_bytes);
        return;
    }

    std::memcpy(dst + 208, &d_f16, sizeof(uint16_t));
    auto* const sc = reinterpret_cast<int8_t*>(dst + 192);
    uint8_t quants[k_q6_k_block_elems];
    const float inv_d = 1.0f / d;
    for (int ib = 0; ib < 16; ++ib) {
        const int ls = std::clamp(static_cast<int>(std::lrint(sub_scales[ib] * inv_d)), -127, 127);
        sc[ib] = static_cast<int8_t>(ls);
        const float dl = d * static_cast<float>(ls);
        const float inv_dl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
        const float* const sub = x + ib * 16;
        for (int k = 0; k < 16; ++k) {
            const int q =
                (inv_dl != 0.0f)
                    ? std::clamp(static_cast<int>(std::lrint(sub[k] * inv_dl)) + 32, 0, 63)
                    : 32;
            quants[ib * 16 + k] = static_cast<uint8_t>(q);
        }
    }

    for (int half = 0; half < 2; ++half) {
        const uint8_t* const lh = quants + half * 128;
        uint8_t* const ql = dst + half * 64;
        uint8_t* const qh = dst + 128 + half * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = lh[l + 0];
            const uint8_t q2 = lh[l + 32];
            const uint8_t q3 = lh[l + 64];
            const uint8_t q4 = lh[l + 96];
            ql[l + 0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                         (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
        }
    }
}

bool is_dir_writable(const std::filesystem::path& dir) noexcept {
    try {
        const std::filesystem::path probe = os::unique_temp_path(dir / ".seppia_write_probe");
        std::FILE* fp = os::open_temp_file_exclusive(probe);
        if (fp == nullptr) return false;
        (void)std::fclose(fp);
        std::error_code ec;
        std::filesystem::remove(probe, ec);
        return true;
    } catch (...) {
        return false;
    }
}

bool has_disk_space_bytes(const std::filesystem::path& dir, std::size_t need_bytes) noexcept {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec || sp.available < need_bytes) return false;
    return is_dir_writable(dir);
}

lora::AliasTable build_lora_alias_table(const ArchConfig& arch) {
    lora::AliasTable aliases{};
    aliases.expected_arch = "nemochonk";
    auto add = [&](const std::string& from, const std::string& to) {
        aliases.exact_aliases[from] = lora::Alias{to, 0, false};
    };
    add("tok_embeddings", "token_embd");
    add("mm_embeddings.tok_embeddings", "token_embd");
    add("token_embd", "token_embd");
    add("output", "output");
    for (int b = 0; b < arch.schedule.num_blocks(); ++b) {
        const std::string pfx = "blk." + std::to_string(b) + ".";
        for (std::string_view leaf : {"attn_q", "attn_k", "attn_v", "attn_gate", "ssm_alpha",
                                      "ssm_beta", "attn_output", "indexer.attn_q_b",
                                      "indexer.attn_k", "indexer.proj", "ffn_up", "ffn_down",
                                      "ffn_latent_down", "ffn_latent_up", "ffn_up_shexp",
                                      "ffn_down_shexp", "ffn_up_exps", "ffn_down_exps"}) {
            const std::string k = pfx + std::string(leaf);
            add(k, k);
        }
    }
    for (std::size_t sub = 0; sub < arch.schedule.sublayer_to_block.size(); ++sub) {
        const int b = arch.schedule.sublayer_to_block[sub];
        const std::string lp = "layers." + std::to_string(sub) + ".";
        const std::string bp = "blk." + std::to_string(b) + ".";
        add(lp + "attention.wq", bp + "attn_q");
        add(lp + "attention.wk", bp + "attn_k");
        add(lp + "attention.wv", bp + "attn_v");
        add(lp + "attention.wo", bp + "attn_output");
        add(lp + "attention.wo_gate", bp + "attn_gate");
        add(lp + "attention.w_decay", bp + "ssm_alpha");
        add(lp + "attention.w_beta", bp + "ssm_beta");
        add(lp + "attention.indexer.wq_b", bp + "indexer.attn_q_b");
        add(lp + "attention.indexer.wk", bp + "indexer.attn_k");
        add(lp + "attention.indexer.weights_proj", bp + "indexer.proj");
        add(lp + "ffn.ffn.w1", bp + "ffn_up");
        add(lp + "ffn.ffn.w2", bp + "ffn_down");
        add(lp + "feed_forward.w1", bp + "ffn_up");
        add(lp + "feed_forward.w2", bp + "ffn_down");
        add(lp + "gate", bp + "ffn_gate_inp");
        add(lp + "routed_expert_down_proj", bp + "ffn_latent_down");
        add(lp + "routed_expert_up_proj", bp + "ffn_latent_up");
        add(lp + "shared_experts.w1", bp + "ffn_up_shexp");
        add(lp + "shared_experts.w2", bp + "ffn_down_shexp");
    }
    return aliases;
}

std::vector<lora::Linear> build_lora_linear_table(const ArchConfig& arch) {
    std::vector<lora::Linear> out;
    const int d = arch.base.hidden;
    const int h = arch.base.gdn_k_heads;
    const int qk = arch.base.gdn_head_dim;
    const int vd = arch.gdp_v_head_dim;
    const int r = arch.num_householder;
    const int qh = arch.base.q_heads;
    const int hd = arch.base.head_dim;
    const int ih = arch.base.indexer_q_heads;
    const int id = arch.base.indexer_head_dim;

    for (int b = 0; b < arch.schedule.num_blocks(); ++b) {
        const BlockSpec& blk = arch.schedule.blocks[static_cast<std::size_t>(b)];
        const std::string pfx = "blk." + std::to_string(b) + ".";
        if (blk.mixer == MixerKind::gdp) {
            out.push_back({pfx + "attn_q", h * qk, d});
            out.push_back({pfx + "attn_k", r * h * qk, d});
            out.push_back({pfx + "attn_v", r * h * vd, d});
            out.push_back({pfx + "attn_gate", h * vd, d});
            out.push_back({pfx + "ssm_alpha", h, d});
            out.push_back({pfx + "ssm_beta", r * h, d});
            out.push_back({pfx + "attn_output", d, h * vd});
        } else {
            out.push_back({pfx + "attn_q", qh * hd, d});
            out.push_back({pfx + "attn_k", hd, d});
            out.push_back({pfx + "attn_v", hd, d});
            out.push_back({pfx + "attn_output", d, qh * hd});
            out.push_back({pfx + "indexer.attn_q_b", ih * id, d});
            out.push_back({pfx + "indexer.attn_k", id, d});
            out.push_back({pfx + "indexer.proj", ih, d});
        }
        if (blk.ffn == FfnKind::dense) {
            out.push_back({pfx + "ffn_up", arch.dense_inter_size, d});
            out.push_back({pfx + "ffn_down", d, arch.dense_inter_size});
        } else if (blk.ffn == FfnKind::moe) {
            out.push_back({pfx + "ffn_latent_down", arch.moe_latent_dim, d});
            out.push_back({pfx + "ffn_latent_up", d, arch.moe_latent_dim});
            out.push_back({pfx + "ffn_up_shexp", arch.moe_inter_size, d});
            out.push_back({pfx + "ffn_down_shexp", d, arch.moe_inter_size});
            if (arch.base.experts > 0) {
                out.push_back({pfx + "ffn_up_exps", arch.moe_inter_size, arch.moe_latent_dim, 0,
                               false, arch.base.experts});
                out.push_back({pfx + "ffn_down_exps", arch.moe_latent_dim, arch.moe_inter_size, 0,
                               false, arch.base.experts});
            }
        }
    }
    return out;
}

}  // namespace

lora::Stack open_adapters(const ArchConfig& arch, std::span<const lora::File> files) {
    const lora::AliasTable aliases = build_lora_alias_table(arch);
    auto stack = lora::open(files, build_lora_linear_table(arch), &aliases);
    for (const auto& target : lora::matched_targets(stack)) {
        if (target.find("ffn_up_exps") != std::string::npos ||
            target.find(".experts.up_proj") != std::string::npos) {
            throw std::invalid_argument(
                "nemochonk: routed-expert up LoRA is not supported for non-gated experts");
        }
    }
    return stack;
}

std::string repacked_mxfp4_cache_filename(uint64_t fingerprint) {
    return "moe_mxfp4_" + os::hex_u64(fingerprint) + ".bin";
}

bool validate_repacked_mxfp4_header(const os::MappedFile& mf,
                                    const RepackedMxfp4Header& want) noexcept {
    if (mf.size() != want.total_file_bytes || mf.data() == nullptr || mf.size() < sizeof(want)) {
        return false;
    }
    RepackedMxfp4Header got{};
    std::memcpy(&got, mf.data(), sizeof(got));
    return std::memcmp(got.magic, want.magic, sizeof(want.magic)) == 0 &&
           got.version == want.version && got.num_layers == want.num_layers &&
           got.experts == want.experts && got.w2_layout == want.w2_layout &&
           got.fingerprint == want.fingerprint && got.blocks_hash == want.blocks_hash &&
           got.w1_stride_bytes == want.w1_stride_bytes &&
           got.w2_stride_bytes == want.w2_stride_bytes &&
           got.w2_plane_offset_bytes == want.w2_plane_offset_bytes &&
           got.layer_stride_bytes == want.layer_stride_bytes &&
           got.total_file_bytes == want.total_file_bytes;
}

weights::ExpertLayout resolve_spilled_mxfp4_w2_layout(bool is_gguf, bool is_file_mmap,
                                                      weights::QuantFormat w13_format,
                                                      weights::QuantFormat w2_format, int hidden,
                                                      int inter,
                                                      bool& noted_gguf_mmap_fallback) noexcept {
    if (w13_format != weights::QuantFormat::mxfp4 ||
        w2_format != weights::QuantFormat::mxfp4 || hidden <= 0 || inter <= 0 ||
        (hidden % 128) != 0 || (inter % 32) != 0) {
        return weights::ExpertLayout::row_major;
    }
    if (is_gguf && is_file_mmap) {
        if (!noted_gguf_mmap_fallback) {
            noted_gguf_mmap_fallback = true;
            perf::state().note("spill_gguf_mmap_row_major_w2",
                               "GGUF read-only file-mmap keeps row_major w2");
        }
        return weights::ExpertLayout::row_major;
    }
    return weights::ExpertLayout::mxfp4_col_g32;
}

std::vector<std::filesystem::path> repacked_mxfp4_cache_dirs(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir) {
    std::vector<std::filesystem::path> dirs;
    if (!qcache_dir.empty()) dirs.push_back(qcache_dir);
    if (!model_path.empty()) {
        std::error_code ec;
        std::filesystem::path model_dir =
            std::filesystem::is_directory(model_path, ec) ? model_path : model_path.parent_path();
        if (model_dir.empty()) model_dir = std::filesystem::path(".");
        if (model_dir != qcache_dir) {
            dirs.push_back(std::move(model_dir));
        }
    }
    return dirs;
}

std::optional<os::MappedFile> find_repacked_mxfp4_cache(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir,
    const RepackedMxfp4Header& want) noexcept {
    try {
        const std::string filename = repacked_mxfp4_cache_filename(want.fingerprint);
        for (const std::filesystem::path& dir : repacked_mxfp4_cache_dirs(model_path, qcache_dir)) {
            const std::filesystem::path candidate = dir / filename;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(candidate, ec) || ec) continue;
            try {
                os::MappedFile existing(candidate);
                if (validate_repacked_mxfp4_header(existing, want)) {
                    return existing;
                }
            } catch (const std::exception&) {
            }
        }
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

std::filesystem::path choose_repack_cache_dir(const std::filesystem::path& model_path,
                                              const std::filesystem::path& qcache_dir,
                                              std::size_t total_file_bytes) {
    constexpr std::size_t k_disk_headroom_bytes = std::size_t{2} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const std::size_t need_bytes =
        total_file_bytes <= k_max - k_disk_headroom_bytes ? total_file_bytes + k_disk_headroom_bytes
                                                          : k_max;
    for (const std::filesystem::path& dir : repacked_mxfp4_cache_dirs(model_path, qcache_dir)) {
        if (has_disk_space_bytes(dir, need_bytes)) return dir;
    }
    if (qcache_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp_dir.empty() && has_disk_space_bytes(tmp_dir, need_bytes)) return tmp_dir;
    }
    const std::size_t need_gib =
        (need_bytes >> 30) + ((need_bytes & ((std::size_t{1} << 30) - 1u)) != 0u ? 1u : 0u);
    throw std::runtime_error("nemochonk::load: insufficient disk space for repacked MXFP4 mmap "
                             "cache (need " +
                             std::to_string(need_gib) +
                             " GiB free; set --qcache-dir to a drive with more space)");
}

void reorder_updates_bf16(const uint16_t* src, uint16_t* dst, int n_heads, int num_updates,
                          int head_dim, int cols) {
    reorder_updates_impl(src, dst, n_heads, num_updates, head_dim, cols);
}

void reorder_updates_f32(const float* src, float* dst, int n_heads, int num_updates, int head_dim,
                         int cols) {
    reorder_updates_impl(src, dst, n_heads, num_updates, head_dim, cols);
}

void concat_gdp_conv1d_f32(const float* q_conv, const float* k_conv, const float* v_conv,
                           float* dst, int n_heads, int qk_dim, int v_dim, int num_updates,
                           int conv_k) {
    if (q_conv == nullptr || k_conv == nullptr || v_conv == nullptr || dst == nullptr ||
        n_heads <= 0 || qk_dim <= 0 || v_dim <= 0 || num_updates <= 0 || conv_k <= 0) {
        throw std::invalid_argument("nemochonk: invalid concat_gdp_conv1d_f32 arguments");
    }
    const std::size_t q_elems =
        checked_mul_bytes(static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(qk_dim),
                          static_cast<std::size_t>(conv_k), "conv1d q");
    const std::size_t k_elems = checked_mul_bytes(
        static_cast<std::size_t>(num_updates) * static_cast<std::size_t>(n_heads) *
            static_cast<std::size_t>(qk_dim),
        static_cast<std::size_t>(conv_k), "conv1d k");
    std::memcpy(dst, q_conv, q_elems * sizeof(float));
    reorder_updates_f32(k_conv, dst + q_elems, n_heads, num_updates, qk_dim, conv_k);
    reorder_updates_f32(v_conv, dst + q_elems + k_elems, n_heads, num_updates, v_dim, conv_k);
}

void wide_read_from_logit(const float* logits, float* out, int n) {
    if (logits == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid wide_read_from_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual read_logit");
        }
        out[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    }
}

void wide_write_from_logit(const float* logits, float* out, int n) {
    if (logits == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid wide_write_from_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual write_logit");
        }
        out[i] = 2.0f / (1.0f + std::exp(-logits[i]));
    }
}

void wide_mix_from_retention_logit(const float* logits, float* out, int n, float max_forget) {
    if (logits == nullptr || out == nullptr || n <= 0 || !std::isfinite(max_forget) ||
        max_forget < 0.0f || max_forget > 1.0f) {
        throw std::invalid_argument("nemochonk: invalid wide_mix_from_retention_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual retention_logit");
        }
        const float sig_neg = 1.0f / (1.0f + std::exp(logits[i]));
        out[i] = 1.0f - max_forget * sig_neg;
    }
}

void wide_mix_from_gguf_matrix(const float* mat3x3, float* out_diag3) {
    if (mat3x3 == nullptr || out_diag3 == nullptr) {
        throw std::invalid_argument("nemochonk: null wide_mix_from_gguf_matrix pointer");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float v = mat3x3[i * 3 + j];
            if (!std::isfinite(v)) {
                throw std::runtime_error("nemochonk: non-finite entry in GGUF hc_*_mix matrix");
            }
            if (i != j && std::fabs(v) > 1e-7f) {
                throw std::runtime_error(
                    "nemochonk: non-diagonal GGUF hc_*_mix matrix is unsupported");
            }
        }
    }
    out_diag3[0] = mat3x3[0];
    out_diag3[1] = mat3x3[4];
    out_diag3[2] = mat3x3[8];
}

void gdp_neg_exp_a_log(const float* a_log, float* out, int n) {
    if (a_log == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid gdp_neg_exp_a_log arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(a_log[i])) {
            throw std::runtime_error("nemochonk: non-finite GDP A_log weight");
        }
        const float val = -std::exp(a_log[i]);
        if (!std::isfinite(val)) {
            throw std::runtime_error("nemochonk: overflow in GDP -exp(A_log)");
        }
        out[i] = val;
    }
}

void quantize_bf16_mxfp8(const uint16_t* w_bf16, const float* qscale_f32_or_null, uint8_t* dst_fp8,
                         uint8_t* dst_e8m0, int rows, int cols) {
    if (w_bf16 == nullptr || dst_fp8 == nullptr || dst_e8m0 == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid MXFP8 quantization arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "mxfp8 groups");
    (void)checked_mul_bytes(total_groups, std::size_t{32}, "mxfp8 elements");

    for (std::size_t g = 0; g < total_groups; ++g) {
        const uint16_t* const src = w_bf16 + g * 32u;
        uint8_t* const dst = dst_fp8 + g * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float w = seppia::bf16_to_f32(src[k]);
            if (!std::isfinite(w)) {
                throw std::invalid_argument("nemochonk: non-finite weight in MXFP8 quantization");
            }
            vals[k] = w;
            amax = std::max(amax, std::fabs(w));
        }

        float inv_s = 0.0f;
        if (qscale_f32_or_null != nullptr) {
            const float s = qscale_f32_or_null[g];
            dst_e8m0[g] = validate_qat_scale_e8m0(s);
            inv_s = 1.0f / s;
        } else if (amax < 1e-30f) {
            dst_e8m0[g] = 0x7Fu;
            std::memset(dst, 0, 32u);
            continue;
        } else {
            int exp = 0;
            const float mant = std::frexp(amax / 448.0f, &exp);
            int e = (mant > 0.5f) ? exp : (exp - 1);
            e = std::clamp(e, -126, 126);
            dst_e8m0[g] = static_cast<uint8_t>(e + 127);
            inv_s = std::ldexp(1.0f, -e);
        }

        for (int k = 0; k < 32; ++k) {
            const float clamped = std::clamp(vals[k] * inv_s, -448.0f, 448.0f);
            dst[k] = seppia::f32_to_fp8_e4m3(clamped);
        }
    }
}

void pack_bf16_to_q8_0_host(const uint16_t* w_bf16, int8_t* dst_qs, uint16_t* dst_ds, int rows,
                            int cols) {
    if (w_bf16 == nullptr || dst_qs == nullptr || dst_ds == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q8_0 host pack arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "q8_0 groups");
    for (std::size_t g = 0; g < total_groups; ++g) {
        const uint16_t* const src = w_bf16 + g * 32u;
        int8_t* const dst = dst_qs + g * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float w = seppia::bf16_to_f32(src[k]);
            if (!std::isfinite(w)) {
                throw std::invalid_argument("nemochonk: non-finite weight in Q8_0 pack");
            }
            vals[k] = w;
            amax = std::max(amax, std::fabs(w));
        }
        const float d = (amax >= 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_ds[g] = seppia::f32_to_f16(d);
        for (int k = 0; k < 32; ++k) {
            const int q = std::clamp(static_cast<int>(std::lrint(vals[k] * inv_d)), -127, 127);
            dst[k] = static_cast<int8_t>(q);
        }
    }
}

void pack_f32_to_q6_k_host(const float* src, void* dst_blocks, int rows, int cols) {
    if (src == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    for (std::size_t b = 0; b < total_blocks; ++b) {
        quantize_q6_k_block(src + b * static_cast<std::size_t>(k_q6_k_block_elems),
                            out + b * k_q6_k_block_bytes);
    }
}

void pack_bf16_to_q6_k_host(const uint16_t* w_bf16, void* dst_blocks, int rows, int cols) {
    if (w_bf16 == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid BF16->Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    float vals[k_q6_k_block_elems];
    for (std::size_t b = 0; b < total_blocks; ++b) {
        const uint16_t* const in = w_bf16 + b * static_cast<std::size_t>(k_q6_k_block_elems);
        for (int k = 0; k < k_q6_k_block_elems; ++k) vals[k] = seppia::bf16_to_f32(in[k]);
        quantize_q6_k_block(vals, out + b * k_q6_k_block_bytes);
    }
}

void pack_q8_0_to_q6_k_host(const void* src_q8_0, void* dst_blocks, int rows, int cols) {
    if (src_q8_0 == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q8_0->Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    constexpr std::size_t k_q8_0_per_q6_k_bytes =
        static_cast<std::size_t>(k_q8_0_blocks_per_q6_k) * k_q8_0_block_bytes;
    (void)checked_mul_bytes(total_blocks, k_q8_0_per_q6_k_bytes, "q8_0 input bytes");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    const auto* const in = static_cast<const uint8_t*>(src_q8_0);
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    float vals[k_q6_k_block_elems];
    for (std::size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* const blk8 = in + b * k_q8_0_per_q6_k_bytes;
        for (int sub = 0; sub < k_q8_0_blocks_per_q6_k; ++sub) {
            const uint8_t* const q8 = blk8 + static_cast<std::size_t>(sub) * k_q8_0_block_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, q8, sizeof(uint16_t));
            const float d = seppia::f16_to_f32(d_bits);
            const auto* const qs = reinterpret_cast<const int8_t*>(q8 + 2);
            for (int k = 0; k < 32; ++k) {
                vals[sub * 32 + k] = d * static_cast<float>(qs[k]);
            }
        }
        quantize_q6_k_block(vals, out + b * k_q6_k_block_bytes);
    }
}

void dequant_f8_e4m3_to_bf16(const uint8_t* w_fp8, const float* qscale_f32, uint16_t* dst_bf16,
                             int rows, int cols) {
    if (w_fp8 == nullptr || qscale_f32 == nullptr || dst_bf16 == nullptr || rows <= 0 ||
        cols <= 0 || (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid F8_E4M3 dequantization arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "f8_e4m3 groups");
    (void)checked_mul_bytes(total_groups, std::size_t{32}, "f8_e4m3 elements");

    for (std::size_t g = 0; g < total_groups; ++g) {
        const float s = qscale_f32[g];
        if (!std::isfinite(s)) {
            throw std::invalid_argument("nemochonk: non-finite F8_E4M3 scale");
        }
        const uint8_t* const src = w_fp8 + g * 32u;
        uint16_t* const dst = dst_bf16 + g * 32u;
        for (int k = 0; k < 32; ++k) {
            dst[k] = seppia::f32_to_bf16(seppia::fp8_e4m3_to_f32(src[k]) * s);
        }
    }
}

void swizzle_mxfp8_scales_host(const uint8_t* linear_e8m0, uint8_t* swizzled_e8m0, int rows,
                               int cols) {
    if (linear_e8m0 == nullptr || swizzled_e8m0 == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid swizzle_mxfp8_scales_host arguments");
    }
    const int n_blks = cols >> 5;
    const int k_sf_tiles = (n_blks + 3) >> 2;
    const int rows_pad = (rows + 127) & ~127;
    const int n_blks_pad = k_sf_tiles << 2;
    const std::size_t out_bytes = static_cast<std::size_t>(rows_pad) *
                                  static_cast<std::size_t>(n_blks_pad);
    std::memset(swizzled_e8m0, 0x7F, out_bytes);
    for (int r = 0; r < rows; ++r) {
        const int r_tile = r >> 7;
        const int r_in = r & 127;
        const int sub_r = r_in & 31;
        const int grp4 = r_in >> 5;
        const uint8_t* const src_row = linear_e8m0 + static_cast<std::size_t>(r) * n_blks;
        for (int kb = 0; kb < n_blks; ++kb) {
            const int k_tile = kb >> 2;
            const int k_in = kb & 3;
            const std::size_t dst_idx =
                (static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(k_sf_tiles) +
                 static_cast<std::size_t>(k_tile)) *
                    512u +
                static_cast<std::size_t>(sub_r * 16 + grp4 * 4 + k_in);
            swizzled_e8m0[dst_idx] = src_row[kb];
        }
    }
}

MoeSpillSlotPlan resolve_moe_spill_slots(const mem::MemoryPlan& plan, const Schedule& schedule,
                                         int num_experts, int top_k) {
    MoeSpillSlotPlan out{};
    if (schedule.num_moe < 0 || num_experts < 0 || (schedule.num_moe && num_experts <= 0)) {
        throw std::invalid_argument("invalid expert dimensions");
    }
    const auto count = static_cast<std::size_t>(schedule.num_moe);
    out.layer_vram_slots.assign(count, num_experts);
    out.layer_fetch_scratch_slots.assign(count, 0);
    if (plan.expert_layers.empty()) return out;
    std::vector<bool> assigned(count);
    int floor = plan.resolved_spill_mode == SpillMode::hybrid ? std::max(1, top_k) : 1;
    for (const auto& layer : plan.expert_layers) {
        const int slots = layer.primary_vram_slots;
        const int fetch = layer.fetch_scratch_slots;
        if (layer.peer_vram_slots || slots < 0 || slots > num_experts || fetch < 0 ||
            (fetch > 0 && fetch >= num_experts - slots) || (slots == 0 && fetch == 0) ||
            (fetch && plan.resolved_spill_mode == SpillMode::hybrid)) {
            throw std::invalid_argument("unsupported expert placement");
        }
        if (layer.layer == schedule.num_blocks()) {
            if (out.mtp_vram_slots >= 0 || fetch) {
                throw std::invalid_argument("invalid MTP expert placement");
            }
            out.mtp_vram_slots = slots;
            continue;
        }
        if (layer.layer < 0 || layer.layer >= schedule.num_blocks()) {
            throw std::invalid_argument("invalid expert block");
        }
        const auto& block = schedule.blocks[static_cast<std::size_t>(layer.layer)];
        const auto index = static_cast<std::size_t>(block.moe_index);
        if (block.ffn != FfnKind::moe || index >= count || assigned[index]) {
            throw std::invalid_argument("unexpected expert block");
        }
        assigned[index] = true;
        out.layer_vram_slots[index] = slots;
        out.layer_fetch_scratch_slots[index] = fetch;
        if (slots < num_experts) {
            out.is_spilled = true;
            floor = std::min(floor, fetch ? 0 : slots);
        }
    }
    if (std::ranges::find(assigned, false) != assigned.end()) {
        throw std::invalid_argument("missing expert block");
    }
    if (out.is_spilled) out.floor_slots = floor;
    return out;
}

weights::DensePlanes mtp_native_planes(const weights::Dense& src, std::size_t raw_bytes) {
    if (src.format == weights::QuantFormat::bf16) {
        return {weights::matrix_elements(src.rows, src.cols) * sizeof(uint16_t)};
    }
    if (src.format == weights::QuantFormat::q8_0) {
        return weights::split_q8_planes(src.rows, src.cols);
    }
    return {raw_bytes};
}

std::optional<MtpBodyPack> mtp_body_pack(const weights::Dense& src, const gpu::Facts& facts) {
    using F = weights::QuantFormat;
    if (src.rows < 256 || src.cols < 256 || src.rows % 16 != 0 || src.cols % 128 != 0 ||
        src.layout != weights::DenseLayout::row_major || src.row_map != nullptr) {
        return std::nullopt;
    }
    if (src.format != F::bf16 && src.format != F::mxfp8 && src.format != F::fp8 &&
        src.format != F::q8_0) {
        return std::nullopt;
    }
    if (facts.has_block_scaled_mma) {
        return MtpBodyPack{F::nvfp4, weights::nvfp4_planes(src.rows, src.cols)};
    }
    if (facts.cc_major >= 8) {
        const auto bytes = weights::s8tc_matrix_bytes(F::q4_0, src.rows, src.cols);
        if (bytes != 0) return MtpBodyPack{F::q4_0, {bytes}};
    }
    return std::nullopt;
}

MtpSource::MtpSource(const weights::checkpoint::Bundle& target,
                     const std::optional<std::filesystem::path>& drafter_path)
    : target_(target) {
    if (drafter_path && !drafter_path->empty()) sidecar_.emplace(*drafter_path);
}

bool same_checkpoint_path(const std::filesystem::path& a,
                          const std::filesystem::path& b) noexcept {
    if (a.empty() && b.empty()) return true;
    if (a.empty() || b.empty()) return false;
    std::error_code ec;
    if (std::filesystem::equivalent(a, b, ec) && !ec) return true;
    ec.clear();
    const std::filesystem::path ca = std::filesystem::weakly_canonical(a, ec);
    if (ec) return a.lexically_normal() == b.lexically_normal();
    const std::filesystem::path cb = std::filesystem::weakly_canonical(b, ec);
    if (ec) return a.lexically_normal() == b.lexically_normal();
    return ca == cb;
}

MtpMxfp4Layout MtpSource::tierable_mxfp4(int trunk_blocks) const {
    const auto aligned = [](std::size_t bytes) { return checked::align_up(bytes, 256); };
    const auto& source = bundle();
    if (source.gguf()) {
        const std::string prefix = "blk." + std::to_string(trunk_blocks) + ".";
        const auto* up = source.find(prefix + "ffn_up_exps.weight");
        const auto* down = source.find(prefix + "ffn_down_exps.weight");
        if (!up || !down || up->storage != weights::Storage::mxfp4 ||
            down->storage != weights::Storage::mxfp4 || !up->bytes || !down->bytes) {
            return {};
        }
        return {checked::add(aligned(up->bytes), aligned(down->bytes)), {up->bytes, down->bytes}};
    }

    bool has_scales = false;
    std::size_t bytes = 0;
    for (const auto& tensor : source.tensors()) {
        const auto& name = tensor.name;
        if (name.find("mtp_layers.") == std::string_view::npos ||
            name.find(".experts.") == std::string_view::npos || name.ends_with(".qscale_act")) {
            continue;
        }
        if (name.ends_with(".trellis")) return {};
        has_scales |= name.ends_with(".weight_scale");
        bytes = checked::add(bytes, aligned(tensor.bytes));
    }
    return has_scales ? MtpMxfp4Layout{bytes, {}} : MtpMxfp4Layout{};
}

}  // namespace seppia::models::nemochonk
