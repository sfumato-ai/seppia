#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "inkling2_chat_fixture.h"
#include "models/common/registry.h"
#include "models/inkling2/arch.h"
#include "weights/nvfp4_reorder.h"
#include "models/inkling2/names.h"
#include "models/inkling2/names.h"
#include "models/inkling2/probe.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::inkling2;
using seppia::models::inkling2::TensorRole;

constexpr uint64_t u64(int v) noexcept { return static_cast<uint64_t>(v); }
constexpr std::size_t sz(int v) noexcept { return static_cast<std::size_t>(v); }

std::vector<float> ramp_f32(std::size_t n, float scale, float bias) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(i) * scale + bias;
    return out;
}

template <class Fn>
void expect_err(Fn&& fn, std::string_view substr, int line) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(substr) != std::string_view::npos) return;
        test::fail_at(__FILE__, line, std::string("unexpected error: ") + e.what());
    } catch (...) {
        test::fail_at(__FILE__, line, "expected std::runtime_error");
    }
    test::fail_at(__FILE__, line, "missing error containing '" + std::string(substr) + "'");
}

void check_f32_exact(std::span<const float> got, std::span<const float> want, int line) {
    if (got.size() != want.size()) {
        test::fail_at(__FILE__, line, "size mismatch: " + std::to_string(got.size()) + " vs " + std::to_string(want.size()));
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        uint32_t ga = 0, wa = 0;
        std::memcpy(&ga, &got[i], sizeof(ga));
        std::memcpy(&wa, &want[i], sizeof(wa));
        if (ga != wa) test::fail_at(__FILE__, line, "bit mismatch at index " + std::to_string(i));
    }
}

template <class Fill>
std::filesystem::path write_gguf(const test::TempDir& tmp, std::string_view name, Fill&& fill) {
    const auto path = tmp.child(name);
    test::GgufWriter w;
    w.header(0, 1);
    w.kv_str("general.architecture", "inkling2_loop");
    fill(w);
    w.emit_tensors();
    w.write_to(path);
    return path;
}

struct MetaPatch {
    std::string_view arch = "inkling2_loop";
    std::string_view u32_key = {};
    uint32_t u32_val = 0;
    bool head_arrays = true;
    bool vary_heads = false;
    bool loop_varying = false;
    bool bad_swa = false;
};

std::filesystem::path write_meta_gguf(const test::TempDir& tmp, std::string_view name, const MetaPatch& m = {}) {
    const std::string pfx = std::string(m.arch) + ".";
    const uint32_t blocks = m.u32_key == "block_count" ? m.u32_val : static_cast<uint32_t>(k_layers);
    constexpr std::array<std::pair<std::string_view, int>, 21> k_kvs = {{
        {"block_count", k_layers}, {"embedding_length", k_hidden}, {"attention.key_length", k_head_dim},
        {"attention.value_length", k_head_dim}, {"attention.key_length_swa", k_head_dim},
        {"attention.value_length_swa", k_head_dim}, {"feed_forward_length", k_inter},
        {"expert_feed_forward_length", k_inter}, {"expert_count", k_experts}, {"expert_used_count", k_top_k},
        {"attention.relative_length", k_d_rel}, {"attention.relative_extent", k_rel_extent},
        {"attention.sliding_window", k_window}, {"shortconv.l_cache", k_conv_k},
        {"attn_res.block_size", k_block_layers}, {"vocab_size", k_vocab_padded},
        {"vocab_size_unpadded", k_vocab_unpadded}, {"loop.start", k_loop_start},
        {"loop.end", k_loop_end}, {"loop.count", k_loop_passes}, {"loop.gate_rank", k_gate_rank},
    }};
    const auto path = tmp.child(name);
    test::GgufWriter w;
    w.header(0, 6u + k_kvs.size());
    w.kv_str("general.architecture", m.arch);
    for (const auto& [k, v] : k_kvs) {
        w.kv_u32(pfx + std::string(k), k == m.u32_key ? m.u32_val : static_cast<uint32_t>(v));
    }
    if (m.head_arrays) {
        std::vector<int32_t> hq(blocks, k_q_heads), hkv(blocks, k_kv_heads);
        if (m.vary_heads && hq.size() > 1) hq[1] -= 8;
        w.kv_i32_array(pfx + "attention.head_count", hq);
        w.kv_i32_array(pfx + "attention.head_count_kv", hkv);
    } else {
        w.kv_u32(pfx + "attention.head_count", static_cast<uint32_t>(k_q_heads));
        w.kv_u32(pfx + "attention.head_count_kv", static_cast<uint32_t>(k_kv_heads));
    }
    w.kv_f32(pfx + "attention.layer_norm_rms_epsilon", 1e-6f);
    std::array<bool, k_layers> swa{};
    for (int l = 0; l < k_layers; ++l) swa[sz(l)] = !is_full_layer(l);
    if (m.bad_swa) swa[5] = true;
    w.kv_bool_array(pfx + "attention.sliding_window_pattern", swa);
    w.kv_bool(pfx + "loop.varying", m.loop_varying);
    w.pad_to(32);
    w.write_to(path);
    return path;
}

void test_llamacpp_name_resolution() {
    test::TempDir tmp("seppia_i2_gguf_names");
    const std::array<float, 4> dummy = {1.0f, 2.0f, 3.0f, 4.0f};
    struct Case { TensorRole role; int layer; const char* canon; const char* legacy; };
    constexpr Case k_cases[] = {
        {TensorRole::final_query, -1, "output_res_query.weight", "output_res_q.weight"},
        {TensorRole::attn_wsink, 0, "blk.0.attn_sink_proj.weight", "blk.0.attn_sink.weight"},
        {TensorRole::attn_k_sconv_weight, 0, "blk.0.attn_k_conv.weight", "blk.0.attn_k_sconv.weight"},
        {TensorRole::attn_k_sconv_static, 5, "blk.5.attn_k_conv.weight", "blk.5.attn_k_sconv.static_w"},
        {TensorRole::q_input_norm, 5, "blk.5.attn_q_inp_norm.weight", "blk.5.attn_q_norm.weight"},
        {TensorRole::attn_wk_dyn, 5, "blk.5.attn_k_conv_proj.weight", "blk.5.attn_k_sconv_proj.weight"},
        {TensorRole::router_bias, 5, "blk.5.exp_probs_b.bias", "blk.5.ffn_gate_inp.bias"},
        {TensorRole::attn_res_query, 5, "blk.5.attn_res_query.weight", "blk.5.attn_res_attn_q.weight"},
        {TensorRole::mlp_res_query, 5, "blk.5.ffn_res_query.weight", "blk.5.attn_res_ffn_q.weight"},
        {TensorRole::loop_attn_down, 6, "blk.6.loop_q_ctrl_down.weight", "blk.6.loop_attn_down.weight"},
        {TensorRole::loop_mlp_gain, 11, "blk.11.loop_ffn_ctrl_gain.weight", "blk.11.loop_ffn_gain.weight"},
        {TensorRole::loop_msg_query, 11, "blk.11.loop_msg_query.weight", nullptr},
        {TensorRole::experts_w13_factor, 0, "blk.0.ffn_gate_up_exps.scale", "blk.0.ffn_gate_up_exps.weight.scale"},
    };
    const weights::checkpoint::Bundle canon(write_gguf(tmp, "canon.gguf", [&](test::GgufWriter& w) {
        for (const Case& c : k_cases) w.add_f32_tensor(c.canon, {4}, dummy);
    }));
    const weights::checkpoint::Bundle legacy(write_gguf(tmp, "legacy.gguf", [&](test::GgufWriter& w) {
        for (const Case& c : k_cases) {
            if (c.legacy != nullptr) w.add_f32_tensor(c.legacy, {4}, dummy);
        }
    }));
    for (const Case& c : k_cases) {
        SEPPIA_TEST_EQ(require_tensor(canon, c.role, c.layer).name, std::string(c.canon));
        SEPPIA_TEST_CHECK(find_tensor(legacy, c.role, c.layer) == nullptr);
    }
    expect_err([&] { (void)require_tensor(canon, TensorRole::attn_wsink, 1); }, "blk.1.attn_sink_proj.weight", __LINE__);
}

void test_inverse_transforms_and_loop_msg_parity() {
    test::TempDir tmp("seppia_i2_xforms");
    constexpr std::size_t k_rel_n = sz(k_d_rel) * sz(k_rel_extent);
    constexpr std::size_t k_kv_n = sz(k_conv_k) * sz(k_kv_dim);
    constexpr std::size_t k_loop_n = sz(k_loop_end - k_loop_start);
    constexpr std::size_t k_row = sz(k_hidden);

    const std::vector<float> rel_orig = ramp_f32(k_rel_n, 0.25f, -10.0f);
    std::vector<float> rel_t(k_rel_n);
    for (int c = 0; c < k_d_rel; ++c) {
        for (int d = 0; d < k_rel_extent; ++d) {
            rel_t[sz(d) * sz(k_d_rel) + sz(c)] = rel_orig[sz(c) * sz(k_rel_extent) + sz(d)];
        }
    }
    const std::vector<float> k_orig = ramp_f32(k_kv_n, 0.125f, 1.0f);
    const std::vector<float> v_orig = ramp_f32(k_kv_n, -0.0625f, -2.0f);
    std::vector<float> k_ft(k_kv_n), v_ft(k_kv_n);
    for (int lag = 0; lag < k_conv_k; ++lag) {
        for (int c = 0; c < k_kv_dim; ++c) {
            const std::size_t si = sz(lag) * sz(k_kv_dim) + sz(c);
            const std::size_t di = sz(c) * sz(k_conv_k) + sz(k_conv_k - 1 - lag);
            k_ft[di] = k_orig[si];
            v_ft[di] = v_orig[si];
        }
    }
    const std::vector<float> slide_k = ramp_f32(k_kv_n, 0.5f, -3.0f);
    const std::vector<float> post_conv = ramp_f32(sz(k_conv_k) * k_row, 0.25f, 1.0f);
    const std::vector<float> q_orig = ramp_f32(k_loop_n * 2u * k_row, 0.01f, 1.0f);
    const std::vector<float> kv_orig = ramp_f32(k_loop_n * 2u * k_row, -0.02f, -0.5f);

    const auto st_dir = tmp.child("st");
    std::filesystem::create_directories(st_dir);
    auto st_t = [](std::string n, std::vector<int64_t> s, std::span<const float> d) {
        return weights::safetensors::WriteTensor{std::move(n), weights::Storage::f32, std::move(s), std::as_bytes(d)};
    };
    weights::safetensors::write_file(st_dir / "model.safetensors", std::vector<weights::safetensors::WriteTensor>{
        st_t("model.llm.layers.0.attn.rel_logits_proj.proj", {k_d_rel, k_rel_extent}, rel_orig),
        st_t("model.llm.layers.5.attn.k_sconv.static_w", {k_conv_k, k_kv_dim}, k_orig),
        st_t("model.llm.layers.5.attn.v_sconv.static_w", {k_conv_k, k_kv_dim}, v_orig),
        st_t("model.llm.middle_cycle_cross_pass_queries", {static_cast<int64_t>(k_loop_n * 2u), k_hidden}, q_orig),
        st_t("model.llm.middle_cycle_cross_pass_kv_queries", {static_cast<int64_t>(k_loop_n * 2u), k_hidden}, kv_orig),
    });
    const weights::checkpoint::Bundle st(st_dir);
    check_f32_exact(read_rel_proj_f32(st, 0), rel_orig, __LINE__);
    check_f32_exact(read_sconv_static_f32(st, TensorRole::attn_k_sconv_static, 5), k_orig, __LINE__);
    check_f32_exact(read_sconv_static_f32(st, TensorRole::attn_v_sconv_static, 5), v_orig, __LINE__);
    const std::vector<float> st_mq = read_message_queries_f32(st);

    const weights::checkpoint::Bundle gg(write_gguf(tmp, "ok.gguf", [&](test::GgufWriter& w) {
        w.add_f32_tensor("blk.0.attn_rel_bias.weight", {u64(k_d_rel), u64(k_rel_extent)}, rel_t);
        w.add_f32_tensor("blk.1.attn_rel_bias.weight", {u64(k_rel_extent), u64(k_d_rel)}, rel_t);
        w.add_f32_tensor("blk.5.attn_k_conv.weight", {u64(k_conv_k), u64(k_kv_dim)}, k_ft);
        w.add_f32_tensor("blk.5.attn_v_conv.weight", {u64(k_conv_k), 1u, u64(k_kv_dim)}, v_ft);
        w.add_f32_tensor("blk.0.attn_k_conv.weight", {u64(k_conv_k), u64(k_kv_dim)}, slide_k);
        w.add_f32_tensor("blk.0.attn_post_conv.weight", {u64(k_conv_k), u64(k_hidden)}, post_conv);
        w.add_f32_tensor("blk.0.ffn_post_conv.weight", {u64(k_conv_k), 1u, u64(k_hidden)}, post_conv);
        w.add_f32_tensor("blk.1.attn_k_conv.weight", {u64(k_kv_dim), u64(k_conv_k)}, slide_k);
        for (std::size_t i = 0; i < k_loop_n; ++i) {
            std::vector<float> stacked(4u * k_row);
            const float* rows[4] = {&q_orig[(2u * i) * k_row], &kv_orig[(2u * i) * k_row],
                                    &kv_orig[(2u * i + 1u) * k_row], &q_orig[(2u * i + 1u) * k_row]};
            for (std::size_t j = 0; j < 4u; ++j) {
                std::copy(rows[j], rows[j] + k_row, stacked.begin() + static_cast<std::ptrdiff_t>(j * k_row));
            }
            w.add_f32_tensor("blk." + std::to_string(k_loop_start + static_cast<int>(i)) + ".loop_msg_query.weight",
                             {u64(k_hidden), 4u}, stacked);
        }
    }));
    check_f32_exact(read_rel_proj_f32(gg, 0), rel_orig, __LINE__);
    check_f32_exact(read_sconv_static_f32(gg, TensorRole::attn_k_sconv_static, 5), k_orig, __LINE__);
    check_f32_exact(read_sconv_static_f32(gg, TensorRole::attn_v_sconv_static, 5), v_orig, __LINE__);
    check_f32_exact(read_sconv_weight_f32(gg, TensorRole::attn_k_sconv_weight, 0, k_kv_dim), slide_k, __LINE__);
    check_f32_exact(read_sconv_weight_f32(gg, TensorRole::attn_sconv_weight, 0, k_hidden), post_conv, __LINE__);
    check_f32_exact(read_sconv_weight_f32(gg, TensorRole::mlp_sconv_weight, 0, k_hidden), post_conv, __LINE__);
    check_f32_exact(read_message_queries_f32(gg), st_mq, __LINE__);
    expect_err([&] { (void)read_rel_proj_f32(gg, 1); }, "unexpected shape", __LINE__);
    expect_err([&] { (void)read_sconv_weight_f32(gg, TensorRole::attn_k_sconv_weight, 1, k_kv_dim); }, "unexpected conv shape", __LINE__);

    const std::vector<float> zeros(4u * k_row, 0.0f);
    const auto inc = write_gguf(tmp, "inc_msg.gguf", [&](test::GgufWriter& w) {
        for (int l = k_loop_start; l < k_loop_end; ++l) {
            if (l != 12) w.add_f32_tensor("blk." + std::to_string(l) + ".loop_msg_query.weight", {u64(k_hidden), 4u}, zeros);
        }
    });
    expect_err([&] { (void)read_message_queries_f32(weights::checkpoint::Bundle(inc)); }, "blk.12.loop_msg_query.weight", __LINE__);
    const auto bad_msg = write_gguf(tmp, "bad_msg.gguf", [&](test::GgufWriter& w) {
        w.add_f32_tensor("blk.6.loop_msg_query.weight", {4u, u64(k_hidden)}, zeros);
    });
    expect_err([&] { (void)read_message_queries_f32(weights::checkpoint::Bundle(bad_msg)); }, "unexpected shape", __LINE__);
}

void test_nvfp4_scale_fail_closed() {
    test::TempDir tmp("seppia_i2_nvfp4_scale");
    const std::vector<float> per_exp = ramp_f32(sz(k_experts), 0.001f, 0.001f);
    const std::array<float, 1> scalar = {0.375f};
    std::vector<float> neg = per_exp, nan_v = per_exp;
    neg[7] = -0.1f;
    nan_v[3] = std::numeric_limits<float>::quiet_NaN();

    const weights::checkpoint::Bundle bundle(write_gguf(tmp, "scales.gguf", [&](test::GgufWriter& w) {
        w.add_f32_tensor("blk.0.ffn_gate_up_exps.scale", {u64(k_experts)}, per_exp);
        w.add_f32_tensor("blk.0.ffn_down_exps.weight.scale", {u64(k_experts)}, per_exp);
        w.add_f32_tensor("blk.1.ffn_gate_up_exps.scale", {1u}, scalar);
        w.add_f32_tensor("blk.3.ffn_gate_up_exps.scale", {17u}, std::vector<float>(17u, 1.0f));
        w.add_f32_tensor("blk.4.ffn_gate_up_exps.scale", {u64(k_experts)}, neg);
        w.add_f32_tensor("blk.5.ffn_gate_up_exps.scale", {u64(k_experts)}, nan_v);
    }));
    check_f32_exact(weights::read_gguf_nvfp4_expert_scales(bundle, "blk.0.ffn_gate_up_exps.weight",
                                                         k_experts, true),
                    per_exp, __LINE__);
    check_f32_exact(weights::read_gguf_nvfp4_expert_scales(bundle, "blk.1.ffn_gate_up_exps.weight",
                                                         k_experts, true),
                    std::vector<float>(sz(k_experts), 0.375f), __LINE__);

    constexpr std::pair<const char*, const char*> k_bad[] = {
        {"blk.0.ffn_down_exps.weight", "missing NVFP4 scale tensor 'blk.0.ffn_down_exps.scale'"},
        {"blk.2.ffn_gate_up_exps.weight", "missing NVFP4 scale tensor"},
        {"blk.3.ffn_gate_up_exps.weight", "has length 17"},
        {"blk.4.ffn_gate_up_exps.weight", "non-finite or negative scale"},
        {"blk.5.ffn_gate_up_exps.weight", "non-finite or negative scale"},
    };
    for (const auto& [tensor, substr] : k_bad) {
        expect_err(
            [&] { (void)weights::read_gguf_nvfp4_expert_scales(bundle, tensor, k_experts, true); },
            substr, __LINE__);
    }

    const std::vector<uint8_t> nv_raw(4u * 36u, 0u);
    const std::array<float, 1> s_a = {0.25f};
    const std::array<float, 1> s_b = {0.5f};
    const weights::checkpoint::Bundle wproj_b(write_gguf(tmp, "wproj_nvfp4.gguf", [&](test::GgufWriter& w) {
        const std::array<uint64_t, 2> ne{64u, 4u};
        w.add_tensor("blk.0.attn_q.weight", ne, 40u,
                     std::as_bytes(std::span<const uint8_t>(nv_raw)));
        w.add_f32_tensor("blk.0.attn_q.scale", {1u}, s_a);
        w.add_tensor("blk.0.attn_k.weight", ne, 40u,
                     std::as_bytes(std::span<const uint8_t>(nv_raw)));
        w.add_f32_tensor("blk.0.attn_k.scale", {1u}, s_a);
        w.add_tensor("blk.0.attn_v.weight", ne, 40u,
                     std::as_bytes(std::span<const uint8_t>(nv_raw)));
        w.add_f32_tensor("blk.0.attn_v.scale", {1u}, s_b);
    }));
    const weights::checkpoint::TensorInfo* tq = wproj_b.find("blk.0.attn_q.weight");
    const weights::checkpoint::TensorInfo* tk = wproj_b.find("blk.0.attn_k.weight");
    const weights::checkpoint::TensorInfo* tv = wproj_b.find("blk.0.attn_v.weight");
    const std::array<const weights::checkpoint::TensorInfo*, 2> same_segs{tq, tk};
    const std::array<const weights::checkpoint::TensorInfo*, 2> diff_segs{tq, tv};
    SEPPIA_TEST_CHECK(can_fuse_wproj_segments(wproj_b, same_segs));
    SEPPIA_TEST_CHECK(!can_fuse_wproj_segments(wproj_b, diff_segs));
}

void test_parse_gguf_metadata_and_rejections() {
    test::TempDir tmp("seppia_i2_probe_gguf");
    const auto valid_path = write_meta_gguf(tmp, "valid.gguf");
    const models::DetectedModel det = models::detect_model(valid_path);
    const ModelConfig want = ModelConfig::inkling2_mini();
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(det.arch_name, std::string("inkling2_loop"));
    const std::pair<int, int> fields[] = {
        {det.config.num_layers, want.num_layers}, {det.config.hidden, want.hidden}, {det.config.q_heads, want.q_heads},
        {det.config.kv_heads, want.kv_heads}, {det.config.head_dim, want.head_dim}, {det.config.inter_size, want.inter_size},
        {det.config.experts, want.experts}, {det.config.top_k, want.top_k}, {det.config.vocab_size, want.vocab_size},
        {det.config.vocab_padded, want.vocab_padded}, {det.config.loop_start, want.loop_start},
        {det.config.loop_end, want.loop_end}, {det.config.loop_passes, want.loop_passes},
        {det.config.gate_rank, want.gate_rank}, {det.config.num_visits, want.num_visits},
        {det.config.full_visits, want.full_visits}, {det.config.sliding_visits, want.sliding_visits},
    };
    for (const auto& [got, exp] : fields) SEPPIA_TEST_EQ(got, exp);
    SEPPIA_TEST_EQ(det.config.rope_kind, RopeKind::alibi_rel);
    validate_gguf_metadata(weights::gguf::File(valid_path));
    validate_gguf_metadata(weights::gguf::File(write_meta_gguf(tmp, "scalar.gguf", {.head_arrays = false})));

    struct BadMeta { const char* file; MetaPatch patch; const char* substr; };
    const BadMeta k_bad[] = {
        {"varloop.gguf", {.loop_varying = true}, "loop.varying=true"},
        {"loop_count.gguf", {.u32_key = "loop.count", .u32_val = 4u}, "loop.count=4"},
        {"loop_start.gguf", {.u32_key = "loop.start", .u32_val = 4u}, "loop.start=4"},
        {"loop_end.gguf", {.u32_key = "loop.end", .u32_val = 16u}, "loop.end=16"},
        {"gate_rank.gguf", {.u32_key = "loop.gate_rank", .u32_val = 32u}, "loop.gate_rank=32"},
        {"blocks.gguf", {.u32_key = "block_count", .u32_val = 32u}, "block_count=32"},
        {"hidden.gguf", {.u32_key = "embedding_length", .u32_val = 4096u}, "embedding_length=4096"},
        {"experts.gguf", {.u32_key = "expert_count", .u32_val = 64u}, "expert_count=64"},
        {"topk.gguf", {.u32_key = "expert_used_count", .u32_val = 4u}, "expert_used_count=4"},
        {"nonuniform.gguf", {.vary_heads = true}, "non-uniform per-layer"},
        {"bad_swa.gguf", {.bad_swa = true}, "sliding_window_pattern"},
        {"legacy_arch.gguf", {.arch = "inkling2"}, "legacy 'inkling2'"},
    };
    for (const BadMeta& c : k_bad) {
        expect_err([&] { (void)models::detect_model(write_meta_gguf(tmp, c.file, c.patch)); }, c.substr, __LINE__);
    }
}

void test_gguf_tokenizer_and_chat_format() {
    test::TempDir tmp("seppia_i2_gguf_tok");
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        tokens.push_back(text::unicode::codepoint_to_utf8(vis ? b : next_cp++));
        types.push_back(1);
    }
    uint32_t eos_id = 0;
    for (std::string_view sp : test::k_inkling2_specials) {
        if (sp == k_end_sampling) eos_id = static_cast<uint32_t>(tokens.size());
        tokens.emplace_back(sp);
        types.push_back(3);
    }
    const auto path = tmp.child("inkling2_tok.gguf");
    test::GgufWriter w;
    w.header(0, 7);
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "inkling2");
    w.kv_str_array("tokenizer.ggml.tokens", tokens);
    w.kv_i32_array("tokenizer.ggml.token_type", types);
    w.kv_u32("tokenizer.ggml.eos_token_id", eos_id);
    w.kv_str("tokenizer.chat_template",
             "{%- for m in messages -%}<|message_{{ 'model' if m.role == 'assistant' else m.role }}|>"
             "<|content_text|>{{ m.content }}<|end_message|>{%- endfor -%}");
    w.pad_to(32);
    w.write_to(path);

    const text::ChatFormat fmt = models::load_chat_format(path);
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("inkling2"));
    SEPPIA_TEST_EQ(fmt.tokenizer().pre_tokenizer(), std::string_view("inkling2"));
    SEPPIA_TEST_EQ(fmt.tokenizer().split_rule(), text::Tokenizer::SplitRule::gpt4_o200k);
    SEPPIA_TEST_EQ(fmt.tokenizer().eos_token_id(), static_cast<int32_t>(eos_id));
    text::ChatOptions opts{};
    opts.enable_thinking = false;
    const text::RenderedPrompt r = fmt.render(
        nlohmann::ordered_json::array({{{"role", "user"}, {"content", "Hello, world!"}}}), nullptr, opts);
    SEPPIA_TEST_CHECK(r.text.find("<|message_user|><|content_text|>Hello, world!<|end_message|>") != std::string::npos);
    SEPPIA_TEST_CHECK(!r.ids.empty());
    SEPPIA_TEST_EQ(fmt.tokenizer().decode(r.ids), r.text);
}

void test_dspark_dynamic_ctx_sizing() {
    using models::inkling2::plan_dspark_ctx_tokens;
    constexpr std::size_t k_bpt = 4096;

    SEPPIA_TEST_EQ(plan_dspark_ctx_tokens(131072, std::size_t{8} << 30, k_bpt, 8), 131072);
    SEPPIA_TEST_EQ(plan_dspark_ctx_tokens(262144, std::size_t{16} << 30, k_bpt, 8), 262144);
    SEPPIA_TEST_EQ(plan_dspark_ctx_tokens(1048576, std::size_t{32} << 30, k_bpt, 8), 1048576);

    const int clamped_24g = plan_dspark_ctx_tokens(262144, std::size_t{512} << 20, k_bpt, 8);
    SEPPIA_TEST_EQ(clamped_24g, 32768);
    SEPPIA_TEST_EQ(clamped_24g % 8, 0);

    const int floor_tiny = plan_dspark_ctx_tokens(131072, std::size_t{1} << 16, k_bpt, 8);
    SEPPIA_TEST_EQ(floor_tiny, 16);

    SEPPIA_TEST_EQ(plan_dspark_ctx_tokens(131072, 0, k_bpt, 8), 131072);

    SEPPIA_TEST_EQ(k_max_prefill_chunk_tokens,
                   seppia::kernels::attn::k_prefill_max_tiles * seppia::kernels::attn::k_prefill_key_tile -
                       k_window);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(0), k_default_prefill_chunk_tokens);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(1024), 1024);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(8192), k_max_prefill_chunk_tokens);
}

}  // namespace

int main() {
    return test::run("model_inkling2_gguf", [] {
        test_llamacpp_name_resolution();
        test_inverse_transforms_and_loop_msg_parity();
        test_nvfp4_scale_fail_closed();
        test_parse_gguf_metadata_and_rejections();
        test_gguf_tokenizer_and_chat_format();
        test_dspark_dynamic_ctx_sizing();
    });
}
