#include "weights/io/safetensors.h"
#include "lora/lora.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/names.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::inkling2;

template <class Fn>
void check_throws_runtime(Fn&& fn, std::string_view expected_substr, int line) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(expected_substr) != std::string_view::npos) return;
        seppia::test::fail_at(__FILE__, line,
                              std::string("unexpected error message: ") + e.what());
    } catch (...) {
        seppia::test::fail_at(__FILE__, line, "wrong exception type");
    }
    seppia::test::fail_at(__FILE__, line, "expected std::runtime_error");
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
        {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight",
         "token_embd_norm.weight"},
        {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query",
         "output_res_query.weight"},
        {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
        {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
        {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
         "model.llm.middle_cycle_cross_pass_queries", nullptr},
        {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
         "model.llm.middle_cycle_cross_pass_kv_queries", nullptr},
    };
    for (const auto& c : cases) {
        SEPPIA_TEST_CHECK(canonical_name(c.role) == c.canonical);
        SEPPIA_TEST_CHECK(safetensors_name(c.role) == c.safetensors);
        SEPPIA_TEST_CHECK(parse_canonical(c.canonical) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(parse_safetensors(c.safetensors) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(safetensors_to_canonical(c.safetensors) == std::string(c.canonical));
        SEPPIA_TEST_CHECK(canonical_to_safetensors(c.canonical) == std::string(c.safetensors));
        if (c.gguf != nullptr) {
            SEPPIA_TEST_CHECK(gguf_name(c.role) == c.gguf);
            SEPPIA_TEST_CHECK(parse_gguf(c.gguf) == TensorKey{c.role, -1});
            SEPPIA_TEST_CHECK(gguf_to_canonical(c.gguf) == std::string(c.canonical));
            SEPPIA_TEST_CHECK(canonical_to_gguf(c.canonical) == std::string(c.gguf));
        } else {
            SEPPIA_TEST_THROWS((void)gguf_name(c.role);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!canonical_to_gguf(c.canonical).has_value());
        }
        SEPPIA_TEST_THROWS((void)canonical_name(c.role, 0);, std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(!parse_gguf("output_res_q.weight").has_value());
    SEPPIA_TEST_CHECK(!parse_gguf("loop_cross_pass_q.weight").has_value());
    SEPPIA_TEST_CHECK(!parse_gguf("loop_cross_pass_kv_q.weight").has_value());
}

void test_layer_mappings() {
    for (int l = 0; l < seppia::models::inkling2::k_layers; ++l) {
        const std::string ls = std::to_string(l);
        const bool full = (l == 5 || l == 11 || l == 17 || l == 23);
        const bool loop = (l >= 6 && l < 18);
        SEPPIA_TEST_CHECK(seppia::models::inkling2::is_full_layer(l) == full);
        SEPPIA_TEST_CHECK(seppia::models::inkling2::is_loop_layer(l) == loop);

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
        struct GgufPair {
            TensorRole role;
            const char* canon;
            const char* legacy;
        };
        constexpr GgufPair k_gguf_pairs[] = {
            {TensorRole::router_bias, "exp_probs_b.bias", "ffn_gate_inp.bias"},
            {TensorRole::attn_wsink, "attn_sink_proj.weight", "attn_sink.weight"},
            {TensorRole::attn_q_scale, "attn_q_clip.weight", "attn_q_l2_clip.scale"},
            {TensorRole::attn_r_scale, "attn_rel_clip.weight", "attn_rel_l2_clip.scale"},
            {TensorRole::attn_rel_proj, "attn_rel_bias.weight", "attn_rel_logits_proj.weight"},
            {TensorRole::attn_sconv_weight, "attn_post_conv.weight", "attn_sconv.weight"},
            {TensorRole::mlp_sconv_weight, "ffn_post_conv.weight", "ffn_sconv.weight"},
        };
        for (const GgufPair& p : k_gguf_pairs) {
            const std::string want = "blk." + ls + "." + p.canon;
            SEPPIA_TEST_CHECK(gguf_name(p.role, l) == want);
            SEPPIA_TEST_CHECK(parse_gguf(want) == TensorKey{p.role, l});
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + "." + p.legacy).has_value());
        }

        const std::string w13_gguf = gguf_name(TensorRole::experts_w13, l);
        const std::string w2_gguf = gguf_name(TensorRole::experts_w2, l);
        SEPPIA_TEST_CHECK(w13_gguf == "blk." + ls + ".ffn_gate_up_exps.weight");
        SEPPIA_TEST_CHECK(w2_gguf == "blk." + ls + ".ffn_down_exps.weight");
        SEPPIA_TEST_CHECK(gguf_scale_name(w13_gguf) == "blk." + ls + ".ffn_gate_up_exps.scale");
        SEPPIA_TEST_CHECK(gguf_scale_name(w2_gguf) == "blk." + ls + ".ffn_down_exps.scale");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w13_factor, l) == gguf_scale_name(w13_gguf));
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w2_factor, l) == gguf_scale_name(w2_gguf));
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w13_gguf)) == TensorKey{TensorRole::experts_w13_factor, l});
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w2_gguf)) == TensorKey{TensorRole::experts_w2_factor, l});
        SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".ffn_gate_up_exps.weight.scale").has_value());
        SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".ffn_down_exps.weight.scale").has_value());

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
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::mlp_res_query, l) == "blk." + ls + ".ffn_res_query.weight");
        SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".ffn_res_query.weight") ==
              TensorKey{TensorRole::mlp_res_query, l});
        SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_res_ffn_q.weight").has_value());
        if (l == 0) {
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_res_query, 0);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_canonical("layers.0.attn_res_query").has_value());
        } else {
            const std::string expected_st = "model.llm.attn_res.attn_queries." + std::to_string(l - 1);
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_res_query, l) == expected_st);
            SEPPIA_TEST_CHECK(parse_safetensors(expected_st) == TensorKey{TensorRole::attn_res_query, l});
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_res_query, l) == "blk." + ls + ".attn_res_query.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_res_query.weight") ==
                  TensorKey{TensorRole::attn_res_query, l});
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_res_attn_q.weight").has_value());
        }

        if (full) {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::q_input_norm, l) ==
                  "model.llm.layers." + ls + ".q_input_norm.weight");
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::q_input_norm, l) ==
                  "blk." + ls + ".attn_q_inp_norm.weight");
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_q_norm.weight").has_value());
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_wk_dyn, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight_proj");
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_wk_dyn, l) ==
                  "blk." + ls + ".attn_k_conv_proj.weight");
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_k_sconv_proj.weight").has_value());
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_static, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.static_w");
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_k_sconv_static, l) ==
                  "blk." + ls + ".attn_k_conv.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_conv.weight") ==
                  TensorKey{TensorRole::attn_k_sconv_static, l});
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_k_sconv.static_w").has_value());
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".attn_norm.weight").has_value());
        } else {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_norm, l) ==
                  "model.llm.layers." + ls + ".attn_norm.weight");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_weight, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight");
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_k_sconv_weight, l) ==
                  "blk." + ls + ".attn_k_conv.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_conv.weight") ==
                  TensorKey{TensorRole::attn_k_sconv_weight, l});
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".attn_k_sconv.weight").has_value());
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::q_input_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".q_input_norm.weight").has_value());
        }

        if (loop) {
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::loop_msg_query, l) ==
                  "blk." + ls + ".loop_msg_query.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".loop_msg_query.weight") ==
                  TensorKey{TensorRole::loop_msg_query, l});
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
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".loop_attn_down.weight").has_value());
        } else {
            SEPPIA_TEST_THROWS((void)canonical_name(TensorRole::loop_attn_down, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".controllers.attn.down_weight").has_value());
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".loop_q_ctrl_down.weight").has_value());
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".loop_msg_query.weight").has_value());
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

void test_inkling2_lora_mappings() {
    namespace i2 = seppia::models::inkling2;
    const lora::AliasTable aliases = i2::lora_aliases();

    auto resolve = [&](std::string_view raw) {
        return aliases.resolve(raw);
    };

    const auto lm_head = resolve("language_model.lm_head");
    SEPPIA_TEST_CHECK(lm_head.has_value() && lm_head->target_key == "unembed" &&
                      lm_head->row_offset == 0);
    const auto st_unembed = resolve("model.llm.unembed.weight");
    SEPPIA_TEST_CHECK(st_unembed.has_value() && st_unembed->target_key == "unembed");
    const auto gguf_emb = resolve("token_embd.weight");
    SEPPIA_TEST_CHECK(gguf_emb.has_value() && gguf_emb->target_key == "embed");

    const auto q0 = resolve("language_model.layers.0.attn.wq_du");
    SEPPIA_TEST_CHECK(q0.has_value() && q0->target_key == "layers.0.attn.wproj" &&
                      q0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::q)]);
    const auto g0 = resolve("language_model.layers.0.attn.gate_attn");
    SEPPIA_TEST_CHECK(g0.has_value() && g0->target_key == "layers.0.attn.wproj" &&
                      g0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::gate)]);
    const auto r0 = resolve("language_model.layers.0.attn.wr_du");
    SEPPIA_TEST_CHECK(r0.has_value() && r0->target_key == "layers.0.attn.wproj" &&
                      r0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::rel)]);
    const auto k0 = resolve("language_model.layers.0.attn.wk_dv");
    SEPPIA_TEST_CHECK(k0.has_value() && k0->target_key == "layers.0.attn.wproj" &&
                      k0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k)]);
    const auto v0 = resolve("language_model.layers.0.attn.wv_dv");
    SEPPIA_TEST_CHECK(v0.has_value() && v0->target_key == "layers.0.attn.wproj" &&
                      v0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::v)]);
    const auto o0 = resolve("language_model.layers.0.attn.wo_ud");
    SEPPIA_TEST_CHECK(o0.has_value() && o0->target_key == "layers.0.attn.wo" && o0->row_offset == 0);
    const auto router0 = resolve("blk.0.ffn_gate_inp.weight");
    SEPPIA_TEST_CHECK(router0.has_value() && router0->target_key == "layers.0.mlp.router.weight");

    SEPPIA_TEST_CHECK(!resolve("layers.0.attn.k_sconv.weight_proj").has_value());
    const auto kd5 = resolve("model.llm.layers.5.attn.k_sconv.weight_proj");
    SEPPIA_TEST_CHECK(kd5.has_value() && kd5->target_key == "layers.5.attn.wproj" &&
                      kd5->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k_dyn)]);

    SEPPIA_TEST_CHECK(!resolve("layers.5.controllers.attn.down_weight").has_value());
    const auto ctrl6 = resolve("model.llm.layers.6.controllers.attn.down_weight");
    SEPPIA_TEST_CHECK(ctrl6.has_value() && ctrl6->target_key == "layers.6.loop.attn.down");
    const auto ctrl6_gguf = resolve("blk.6.loop_q_ctrl_down.weight");
    SEPPIA_TEST_CHECK(ctrl6_gguf.has_value() && ctrl6_gguf->target_key == "layers.6.loop.attn.down");
    const auto sink0_gguf = resolve("blk.0.attn_sink_proj.weight");
    SEPPIA_TEST_CHECK(sink0_gguf.has_value() && sink0_gguf->target_key == "layers.0.attn.wproj" &&
                      sink0_gguf->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::sink)]);
    const auto kdyn5_gguf = resolve("blk.5.attn_k_conv_proj.weight");
    SEPPIA_TEST_CHECK(kdyn5_gguf.has_value() && kdyn5_gguf->target_key == "layers.5.attn.wproj" &&
                      kdyn5_gguf->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k_dyn)]);
    SEPPIA_TEST_CHECK(!resolve("blk.0.attn_sink.weight").has_value());
    SEPPIA_TEST_CHECK(!resolve("blk.5.attn_k_sconv_proj.weight").has_value());
    SEPPIA_TEST_CHECK(!resolve("blk.6.loop_attn_down.weight").has_value());

    test::TempDir tmp("seppia_inkling2_lora");
    const std::filesystem::path dir = tmp.child("rosetta_mini");
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir / "adapter_config.json", std::ios::binary);
        cfg << R"({"r": 4, "lora_alpha": 4, "use_rslora": false})";
    }
    const std::vector<std::byte> a_h(static_cast<std::size_t>(4) * i2::k_hidden * 2u,
                                     std::byte{0x3F});
    const std::vector<std::byte> b_q(
        static_cast<std::size_t>(i2::k_q_heads * i2::k_head_dim) * 4u * 2u, std::byte{0x3F});
    const std::vector<std::byte> b_k(static_cast<std::size_t>(i2::k_kv_dim) * 4u * 2u,
                                     std::byte{0x3F});
    const std::vector<std::byte> a_o(
        static_cast<std::size_t>(4) * (i2::k_q_heads * i2::k_head_dim) * 2u, std::byte{0x3F});
    const std::vector<std::byte> b_o(static_cast<std::size_t>(i2::k_hidden) * 4u * 2u,
                                     std::byte{0x3F});
    const std::vector<std::byte> b_head(static_cast<std::size_t>(i2::k_vocab_padded) * 4u * 2u,
                                        std::byte{0x3F});
    const std::vector<std::byte> a_w1(static_cast<std::size_t>(1) * 4u * i2::k_hidden * 2u,
                                      std::byte{0x3F});
    const std::vector<std::byte> b_w1(
        static_cast<std::size_t>(i2::k_experts) * i2::k_inter * 4u * 2u, std::byte{0x3F});
    const std::vector<std::byte> a_w2(
        static_cast<std::size_t>(i2::k_experts) * 4u * i2::k_inter * 2u, std::byte{0x3F});
    const std::vector<std::byte> b_w2(static_cast<std::size_t>(1) * i2::k_hidden * 4u * 2u,
                                      std::byte{0x3F});

    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"language_model.layers.0.attn.wq_du.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.layers.0.attn.wq_du.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_q_heads * i2::k_head_dim), 4}, b_q},
        {"language_model.layers.0.attn.wk_dv.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.layers.0.attn.wk_dv.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_kv_dim), 4}, b_k},
        {"language_model.layers.0.attn.wo_ud.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_q_heads * i2::k_head_dim)}, a_o},
        {"language_model.layers.0.attn.wo_ud.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_hidden), 4}, b_o},
        {"language_model.lm_head.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.lm_head.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_vocab_padded), 4}, b_head},
        {"language_model.layers.0.mlp.experts.w1.lora_A.weight", weights::Storage::bf16,
         {1, 4, static_cast<uint64_t>(i2::k_hidden)}, a_w1},
        {"language_model.layers.0.mlp.experts.w1.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), static_cast<uint64_t>(i2::k_inter), 4}, b_w1},
        {"language_model.layers.0.mlp.experts.w3.lora_A.weight", weights::Storage::bf16,
         {1, 4, static_cast<uint64_t>(i2::k_hidden)}, a_w1},
        {"language_model.layers.0.mlp.experts.w3.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), static_cast<uint64_t>(i2::k_inter), 4}, b_w1},
        {"language_model.layers.0.mlp.experts.w2.lora_A.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), 4, static_cast<uint64_t>(i2::k_inter)}, a_w2},
        {"language_model.layers.0.mlp.experts.w2.lora_B.weight", weights::Storage::bf16,
         {1, static_cast<uint64_t>(i2::k_hidden), 4}, b_w2},
    };
    weights::safetensors::write_file(dir / "adapter_model.safetensors", tensors);

    const std::vector<lora::File> files = {lora::File{dir, 1.0f}};
    const lora::AliasTable open_aliases = i2::lora_aliases();
    const lora::Stack stack =
        lora::open(files, i2::lora_linears(i2::k_vocab_padded), &open_aliases);
    SEPPIA_TEST_EQ(stack.stats.size(), std::size_t{1});
    SEPPIA_TEST_EQ(stack.stats[0].matched_adapters, std::size_t{7});
    SEPPIA_TEST_EQ(stack.stats[0].skipped_tensors, std::size_t{0});
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "layers.0.attn.wproj") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "layers.0.attn.wo") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "unembed") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "layers.0.mlp.experts.w1") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "layers.0.mlp.experts.w3") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(stack, "layers.0.mlp.experts.w2") != nullptr);

    const std::size_t w1_bytes =
        lora::moe_factor_bytes(stack, "layers.0.mlp.experts.w1");
    SEPPIA_TEST_CHECK(w1_bytes >= a_w1.size() + b_w1.size());
    std::vector<std::byte> w1_buf(w1_bytes);
    const std::vector<lora::MoeFactors> w1_items = lora::read_moe_factors_host(
        stack, "layers.0.mlp.experts.w1", w1_buf.data(),
        reinterpret_cast<std::uintptr_t>(w1_buf.data()));
    SEPPIA_TEST_EQ(w1_items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(w1_items[0].a_experts, 1);
    SEPPIA_TEST_EQ(w1_items[0].b_experts, i2::k_experts);
    SEPPIA_TEST_EQ(w1_items[0].rank, 4);
    SEPPIA_TEST_EQ(w1_items[0].out_rows, i2::k_inter);

    const std::size_t w2_bytes =
        lora::moe_factor_bytes(stack, "layers.0.mlp.experts.w2");
    std::vector<std::byte> w2_buf(w2_bytes);
    const std::vector<lora::MoeFactors> w2_items = lora::read_moe_factors_host(
        stack, "layers.0.mlp.experts.w2", w2_buf.data(),
        reinterpret_cast<std::uintptr_t>(w2_buf.data()));
    SEPPIA_TEST_EQ(w2_items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(w2_items[0].a_experts, i2::k_experts);
    SEPPIA_TEST_EQ(w2_items[0].b_experts, 1);
    SEPPIA_TEST_EQ(w2_items[0].rank, 4);
    SEPPIA_TEST_EQ(w2_items[0].out_rows, i2::k_hidden);

    const lora::HostFactors wp =
        lora::read_host(stack, "layers.0.attn.wproj");
    SEPPIA_TEST_EQ(wp.items.size(), std::size_t{2});
    SEPPIA_TEST_EQ(wp.items[0].row_offset, i2::k_seg_begin[i2::seg_index(i2::Seg::q)]);
    SEPPIA_TEST_EQ(wp.items[1].row_offset, i2::k_seg_begin[i2::seg_index(i2::Seg::k)]);

    const auto peft_q = resolve("base_model.model.model.language_model.layers.0.self_attn.q_proj.linear");
    SEPPIA_TEST_CHECK(peft_q.has_value() && peft_q->target_key == "layers.0.attn.wproj" &&
                      peft_q->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::q)]);
    const auto peft_gate = resolve("base_model.model.model.language_model.layers.0.self_attn.o_proj.gate_proj");
    SEPPIA_TEST_CHECK(peft_gate.has_value() && peft_gate->target_key == "layers.0.attn.wproj" &&
                      peft_gate->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::gate)]);
    const auto peft_rel =
        resolve("base_model.model.model.language_model.layers.0.self_attn.relative_position_bias.linear");
    SEPPIA_TEST_CHECK(peft_rel.has_value() && peft_rel->target_key == "layers.0.attn.wproj" &&
                      peft_rel->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::rel)]);
    SEPPIA_TEST_EQ(peft_rel->row_offset, 6144);
    const auto peft_k = resolve("base_model.model.model.language_model.layers.0.self_attn.k_proj.linear");
    SEPPIA_TEST_CHECK(peft_k.has_value() && peft_k->target_key == "layers.0.attn.wproj" &&
                      peft_k->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k)]);
    const auto peft_v = resolve("base_model.model.model.language_model.layers.0.self_attn.v_proj.linear");
    SEPPIA_TEST_CHECK(peft_v.has_value() && peft_v->target_key == "layers.0.attn.wproj" &&
                      peft_v->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::v)]);
    const auto peft_o = resolve("base_model.model.model.language_model.layers.0.self_attn.o_proj.linear");
    SEPPIA_TEST_CHECK(peft_o.has_value() && peft_o->target_key == "layers.0.attn.wo" &&
                      peft_o->row_offset == 0);

    for (const auto& [gate, target] : std::array<std::pair<std::string_view, std::string_view>, 4>{{
             {"q_message_gate", "attn"},
             {"k_message_gate", "k"},
             {"v_message_gate", "v"},
             {"mlp_message_gate", "mlp"},
         }}) {
        for (const auto& [proj, part] : std::array<std::pair<std::string_view, std::string_view>, 3>{{
                 {"down_proj", "down"},
                 {"forget_gate_proj", "forget"},
                 {"message_gate_proj", "gain"},
             }}) {
            const std::string non_loop = "layers.5." + std::string(gate) + "." + std::string(proj);
            SEPPIA_TEST_CHECK(!resolve(non_loop).has_value());
            const std::string loop_key = "base_model.model.model.language_model.layers.6." +
                                         std::string(gate) + "." + std::string(proj);
            const auto hit = resolve(loop_key);
            SEPPIA_TEST_CHECK(hit.has_value());
            SEPPIA_TEST_EQ(hit->target_key,
                           "layers.6.loop." + std::string(target) + "." + std::string(part));
            SEPPIA_TEST_EQ(hit->row_offset, 0);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("model_name_map", [] {
        test_gguf_arch_validation();
        test_global_mappings();
        test_layer_mappings();
        test_gptq_mappings();
        test_inkling2_lora_mappings();
    });
}
