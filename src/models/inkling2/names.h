#pragma once

#include "lora/lora.h"
#include "models/inkling2/arch.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::model {

inline constexpr std::string_view k_gguf_arch = "inkling2_loop";
inline constexpr std::string_view k_legacy_gguf_arch = "inkling2";

constexpr bool is_supported_gguf_arch(std::string_view arch) noexcept {
    return arch == k_gguf_arch;
}

void validate_gguf_arch(std::string_view arch);

enum class TensorRole : uint8_t {
    embed,
    embed_norm,
    final_query,
    final_norm,
    unembed,
    loop_cross_pass_queries,
    loop_cross_pass_kv_queries,

    attn_norm,
    q_input_norm,
    k_input_norm,
    v_input_norm,
    mlp_norm,

    attn_wproj,
    attn_wq,
    attn_wgate,
    attn_wr,
    attn_wsink,
    attn_wk,
    attn_wv,
    attn_wk_dyn,
    attn_wv_dyn,
    attn_wo,

    attn_q_scale,
    attn_r_scale,
    attn_rel_proj,
    attn_k_sconv_static,
    attn_v_sconv_static,
    attn_k_sconv_weight,
    attn_v_sconv_weight,
    attn_sconv_weight,
    mlp_sconv_weight,

    router_weight,
    router_bias,
    attn_res_query,
    mlp_res_query,

    loop_msg_query,
    loop_attn_down,
    loop_attn_forget,
    loop_attn_gain,
    loop_k_down,
    loop_k_forget,
    loop_k_gain,
    loop_v_down,
    loop_v_forget,
    loop_v_gain,
    loop_mlp_down,
    loop_mlp_forget,
    loop_mlp_gain,

    experts_w13,
    experts_w13_scale,
    experts_w13_amax,
    experts_w13_outer_scale_denom,
    experts_w13_factor,
    experts_w2,
    experts_w2_scale,
    experts_w2_amax,
    experts_w2_outer_scale_denom,
    experts_w2_factor,
};

struct TensorKey {
    TensorRole role = TensorRole::embed;
    int layer = -1;

    constexpr bool operator==(const TensorKey&) const noexcept = default;
};

enum class GptqPart : uint8_t {
    qweight,
    scales,
    qzeros,
};

struct GptqNames {
    std::string qweight;
    std::string scales;
    std::string qzeros;

    bool operator==(const GptqNames&) const = default;
};

struct GptqKey {
    TensorRole role = TensorRole::unembed;
    int layer = -1;
    GptqPart part = GptqPart::qweight;

    constexpr bool operator==(const GptqKey&) const noexcept = default;
};

constexpr bool is_layer_role(TensorRole role) noexcept {
    return static_cast<uint8_t>(role) >= static_cast<uint8_t>(TensorRole::attn_norm);
}

std::string canonical_name(TensorRole role, int layer = -1);
std::string safetensors_name(TensorRole role, int layer = -1);
std::string gguf_name(TensorRole role, int layer = -1);
std::string canonical_name(TensorRole role, int layer,
                           const seppia::models::inkling2::ArchParams& arch);
std::string safetensors_name(TensorRole role, int layer,
                             const seppia::models::inkling2::ArchParams& arch);
std::string gguf_name(TensorRole role, int layer,
                      const seppia::models::inkling2::ArchParams& arch);
std::string gguf_scale_name(std::string_view tensor_name);
GptqNames gptq_names(TensorRole role, int layer = -1);
GptqNames gptq_names(TensorRole role, int layer,
                     const seppia::models::inkling2::ArchParams& arch);

std::optional<TensorKey> parse_canonical(std::string_view name);
std::optional<TensorKey> parse_safetensors(std::string_view name);
std::optional<TensorKey> parse_gguf(std::string_view name);
std::optional<GptqKey> parse_gptq(std::string_view name);

std::optional<std::string> safetensors_to_canonical(std::string_view name);
std::optional<std::string> gguf_to_canonical(std::string_view name);
std::optional<std::string> canonical_to_safetensors(std::string_view name);
std::optional<std::string> canonical_to_gguf(std::string_view name);

}  // namespace seppia::model

namespace seppia::models::inkling2 {

std::string lora_expert_key(int layer, std::string_view proj);
std::vector<lora::Linear> lora_linears(int emb_rows,
                                       const ArchParams& arch = ArchParams::production());
lora::AliasTable lora_aliases(std::string expected_arch = {},
                              const ArchParams& arch = ArchParams::production());

}  // namespace seppia::models::inkling2
