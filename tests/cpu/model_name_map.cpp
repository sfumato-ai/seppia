#include "models/inkling2/name_map.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include "models/inkling2/arch.h"

namespace {

using namespace seppia;
using namespace seppia::model;

template <class Fn>
void check_throws_runtime(Fn&& fn, std::string_view expected_substr, int line) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(expected_substr) != std::string_view::npos) return;
        std::fprintf(stderr, "model_name_map:%d: unexpected error message: %s\n", line, e.what());
        std::exit(EXIT_FAILURE);
    } catch (...) {
        std::fprintf(stderr, "model_name_map:%d: wrong exception type\n", line);
        std::exit(EXIT_FAILURE);
    }
    std::fprintf(stderr, "model_name_map:%d: expected std::runtime_error\n", line);
    std::exit(EXIT_FAILURE);
}

void test_gguf_arch_validation() {
    SEPPIA_TEST_CHECK(is_supported_gguf_arch("inkling2_loop"));
    SEPPIA_TEST_CHECK(!is_supported_gguf_arch("inkling2"));
    SEPPIA_TEST_CHECK(!is_supported_gguf_arch("llama"));
    validate_gguf_arch("inkling2_loop");

    check_throws_runtime([] { validate_gguf_arch("inkling2"); }, "legacy 'inkling2'", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("inkling2"); }, "inkling2_loop", __LINE__);
    check_throws_runtime([] { validate_gguf_arch(""); }, "unsupported GGUF architecture", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("llama"); }, "llama", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("INKLING2_LOOP"); }, "INKLING2_LOOP", __LINE__);
}

void test_global_mappings() {
    struct Case {
        TensorRole role;
        const char* canonical;
        const char* safetensors;
        const char* gguf;
    };
    constexpr Case cases[] = {
        {TensorRole::embed, "embed", "model.llm.embed.weight", "token_embd.weight"},
        {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight", "token_embd_norm.weight"},
        {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query", "output_res_q.weight"},
        {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
        {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
        {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
         "model.llm.middle_cycle_cross_pass_queries", "loop_cross_pass_q.weight"},
        {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
         "model.llm.middle_cycle_cross_pass_kv_queries", "loop_cross_pass_kv_q.weight"},
    };
    for (const auto& c : cases) {
        SEPPIA_TEST_CHECK(canonical_name(c.role) == c.canonical);
        SEPPIA_TEST_CHECK(safetensors_name(c.role) == c.safetensors);
        SEPPIA_TEST_CHECK(gguf_name(c.role) == c.gguf);
        SEPPIA_TEST_CHECK(parse_canonical(c.canonical) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(parse_safetensors(c.safetensors) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(parse_gguf(c.gguf) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(safetensors_to_canonical(c.safetensors) == std::string(c.canonical));
        SEPPIA_TEST_CHECK(gguf_to_canonical(c.gguf) == std::string(c.canonical));
        SEPPIA_TEST_CHECK(canonical_to_safetensors(c.canonical) == std::string(c.safetensors));
        SEPPIA_TEST_CHECK(canonical_to_gguf(c.canonical) == std::string(c.gguf));
        SEPPIA_TEST_THROWS((void)canonical_name(c.role, 0);, std::invalid_argument);
    }
}

void test_layer_mappings() {
    for (int l = 0; l < seppia::models::inkling2::k_layers; ++l) {
        const std::string ls = std::to_string(l);
        const bool full = (l == 5 || l == 11 || l == 17 || l == 23);
        const bool loop = (l >= 6 && l < 18);
        SEPPIA_TEST_CHECK(is_full_layer(l) == full);
        SEPPIA_TEST_CHECK(is_loop_layer(l) == loop);

        SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_wproj, l) == "blk." + ls + ".attn_qkv.weight");
        SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_qkv.weight") == TensorKey{TensorRole::attn_wproj, l});
        SEPPIA_TEST_CHECK(gguf_to_canonical("blk." + ls + ".attn_qkv.weight") == "layers." + ls + ".attn.wproj");
        SEPPIA_TEST_CHECK(!canonical_to_safetensors("layers." + ls + ".attn.wproj").has_value());
        SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_wproj, l);, std::invalid_argument);

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_wo, l) == "model.llm.layers." + ls + ".attn.wo_ud.weight");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_wo, l) == "blk." + ls + ".attn_output.weight");
        SEPPIA_TEST_CHECK(parse_safetensors("model.llm.layers." + ls + ".attn.wo_ud.weight") ==
              TensorKey{TensorRole::attn_wo, l});
        SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_output.weight") == TensorKey{TensorRole::attn_wo, l});

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::router_weight, l) == "model.llm.layers." + ls + ".mlp.gate.weight");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::router_weight, l) == "blk." + ls + ".ffn_gate_inp.weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::router_bias, l) == "model.llm.layers." + ls + ".mlp.gate.bias");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::router_bias, l) == "blk." + ls + ".ffn_gate_inp.bias");

        const std::string w13_gguf = gguf_name(TensorRole::experts_w13, l);
        const std::string w2_gguf = gguf_name(TensorRole::experts_w2, l);
        SEPPIA_TEST_CHECK(w13_gguf == "blk." + ls + ".ffn_gate_up_exps.weight");
        SEPPIA_TEST_CHECK(w2_gguf == "blk." + ls + ".ffn_down_exps.weight");
        SEPPIA_TEST_CHECK(gguf_scale_name(w13_gguf) == "blk." + ls + ".ffn_gate_up_exps.weight.scale");
        SEPPIA_TEST_CHECK(gguf_scale_name(w2_gguf) == "blk." + ls + ".ffn_down_exps.weight.scale");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w13_factor, l) == gguf_scale_name(w13_gguf));
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w2_factor, l) == gguf_scale_name(w2_gguf));
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w13_gguf)) == TensorKey{TensorRole::experts_w13_factor, l});
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w2_gguf)) == TensorKey{TensorRole::experts_w2_factor, l});

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_scale, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_scale");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_amax, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_amax");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_outer_scale_denom, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_outer_scale_denominator");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_scale, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_scale");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_amax, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_amax");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_outer_scale_denom, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_outer_scale_denominator");

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::mlp_res_query, l) == "model.llm.attn_res.mlp_queries." + ls);
        SEPPIA_TEST_CHECK(parse_safetensors("model.llm.attn_res.mlp_queries." + ls) ==
              TensorKey{TensorRole::mlp_res_query, l});
        if (l == 0) {
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_res_query, 0);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_canonical("layers.0.attn_res_query").has_value());
        } else {
            const std::string expected_st = "model.llm.attn_res.attn_queries." + std::to_string(l - 1);
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_res_query, l) == expected_st);
            SEPPIA_TEST_CHECK(parse_safetensors(expected_st) == TensorKey{TensorRole::attn_res_query, l});
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_res_query, l) == "blk." + ls + ".attn_res_attn_q.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_res_attn_q.weight") ==
                  TensorKey{TensorRole::attn_res_query, l});
        }

        if (full) {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::q_input_norm, l) ==
                  "model.llm.layers." + ls + ".q_input_norm.weight");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_wk_dyn, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight_proj");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_static, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.static_w");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_sconv.static_w") ==
                  TensorKey{TensorRole::attn_k_sconv_static, l});
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".attn_norm.weight").has_value());
        } else {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_norm, l) ==
                  "model.llm.layers." + ls + ".attn_norm.weight");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_weight, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_sconv.weight") ==
                  TensorKey{TensorRole::attn_k_sconv_weight, l});
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::q_input_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".q_input_norm.weight").has_value());
        }

        if (loop) {
            constexpr TensorRole loop_roles[] = {
                TensorRole::loop_attn_down,  TensorRole::loop_attn_forget, TensorRole::loop_attn_gain,
                TensorRole::loop_k_down,     TensorRole::loop_k_forget,    TensorRole::loop_k_gain,
                TensorRole::loop_v_down,     TensorRole::loop_v_forget,    TensorRole::loop_v_gain,
                TensorRole::loop_mlp_down,   TensorRole::loop_mlp_forget,  TensorRole::loop_mlp_gain,
            };
            for (const TensorRole r : loop_roles) {
                const std::string c = canonical_name(r, l);
                const std::string st = safetensors_name(r, l);
                const std::string gg = gguf_name(r, l);
                SEPPIA_TEST_CHECK(parse_canonical(c) == TensorKey{r, l});
                SEPPIA_TEST_CHECK(parse_safetensors(st) == TensorKey{r, l});
                SEPPIA_TEST_CHECK(parse_gguf(gg) == TensorKey{r, l});
            }
        } else {
            SEPPIA_TEST_THROWS((void)canonical_name(TensorRole::loop_attn_down, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".controllers.attn.down_weight").has_value());
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".loop_attn_down.weight").has_value());
        }
    }

    SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.attn_res.attn_queries.23").has_value());
    SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.attn_res.mlp_queries.24").has_value());
    SEPPIA_TEST_CHECK(!parse_gguf("blk.24.attn_output.weight").has_value());
    SEPPIA_TEST_CHECK(!parse_canonical("layers.24.attn.wo").has_value());
    SEPPIA_TEST_THROWS((void)gguf_scale_name("");, std::invalid_argument);
}

void test_gptq_mappings() {
    const GptqNames unembed = gptq_names(TensorRole::unembed);
    SEPPIA_TEST_CHECK(unembed.qweight == "unembed.qweight");
    SEPPIA_TEST_CHECK(unembed.scales == "unembed.scales");
    SEPPIA_TEST_CHECK(unembed.qzeros == "unembed.qzeros");
    SEPPIA_TEST_CHECK(parse_gptq(unembed.qweight) == GptqKey{TensorRole::unembed, -1, GptqPart::qweight});
    SEPPIA_TEST_CHECK(parse_gptq(unembed.scales) == GptqKey{TensorRole::unembed, -1, GptqPart::scales});
    SEPPIA_TEST_CHECK(parse_gptq(unembed.qzeros) == GptqKey{TensorRole::unembed, -1, GptqPart::qzeros});

    for (int l : {0, 5, 11, 23}) {
        const std::string ls = std::to_string(l);
        const GptqNames wp = gptq_names(TensorRole::attn_wproj, l);
        SEPPIA_TEST_CHECK(wp.qweight == "layers." + ls + ".attn.wproj.qweight");
        SEPPIA_TEST_CHECK(wp.scales == "layers." + ls + ".attn.wproj.scales");
        SEPPIA_TEST_CHECK(wp.qzeros == "layers." + ls + ".attn.wproj.qzeros");
        SEPPIA_TEST_CHECK(parse_gptq(wp.qweight) == GptqKey{TensorRole::attn_wproj, l, GptqPart::qweight});
        SEPPIA_TEST_CHECK(parse_gptq(wp.scales) == GptqKey{TensorRole::attn_wproj, l, GptqPart::scales});
        SEPPIA_TEST_CHECK(parse_gptq(wp.qzeros) == GptqKey{TensorRole::attn_wproj, l, GptqPart::qzeros});

        const GptqNames wo = gptq_names(TensorRole::attn_wo, l);
        SEPPIA_TEST_CHECK(wo.qweight == "layers." + ls + ".attn.wo.qweight");
        SEPPIA_TEST_CHECK(wo.scales == "layers." + ls + ".attn.wo.scales");
        SEPPIA_TEST_CHECK(wo.qzeros == "layers." + ls + ".attn.wo.qzeros");
        SEPPIA_TEST_CHECK(parse_gptq(wo.qweight) == GptqKey{TensorRole::attn_wo, l, GptqPart::qweight});
        SEPPIA_TEST_CHECK(parse_gptq(wo.scales) == GptqKey{TensorRole::attn_wo, l, GptqPart::scales});
        SEPPIA_TEST_CHECK(parse_gptq(wo.qzeros) == GptqKey{TensorRole::attn_wo, l, GptqPart::qzeros});
    }

    SEPPIA_TEST_CHECK(!parse_gptq("layers.24.attn.wo.qweight").has_value());
    SEPPIA_TEST_CHECK(!parse_gptq("layers.0.attn.wo.bias").has_value());
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::embed);, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::unembed, 0);, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::attn_wo, 24);, std::invalid_argument);
}

}  // namespace

int main() {
    return seppia::test::run("model_name_map", [] {
        test_gguf_arch_validation();
        test_global_mappings();
        test_layer_mappings();
        test_gptq_mappings();
    });
}
