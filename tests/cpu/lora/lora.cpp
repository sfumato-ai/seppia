#include "core/convert.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "weights/io/safetensors.h"
#include "weights/bundle.h"
#include "gguf_writer.h"
#include "lora/lora.h"
#include "test_support.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

std::vector<std::byte> to_bytes(const std::vector<float>& v) {
    std::vector<std::byte> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::byte> to_bf16_bytes(const std::vector<float>& v) {
    std::vector<uint16_t> bf(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) bf[i] = f32_to_bf16(v[i]);
    std::vector<std::byte> out(bf.size() * sizeof(uint16_t));
    if (!out.empty()) std::memcpy(out.data(), bf.data(), out.size());
    return out;
}

struct GgufTensorSpec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t ggml_type = 0;
    std::vector<std::byte> data;
};

void write_gguf_lora(const std::filesystem::path& path, std::string_view arch, float alpha,
                     const std::vector<GgufTensorSpec>& tensors,
                     std::string_view general_type = "adapter",
                     std::string_view adapter_type = "lora") {
    test::GgufWriter w;
    w.header(tensors.size(), 4);
    w.kv_str("general.type", general_type);
    w.kv_str("adapter.type", adapter_type);
    w.kv_str("general.architecture", arch);
    w.kv_f32("adapter.lora.alpha", alpha);

    uint64_t offset = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (const uint64_t d : t.ne) w.pod<uint64_t>(d);
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(offset);
        offset = ((offset + t.data.size() + 31u) / 32u) * 32u;
    }

    w.pad_to(32);
    const std::size_t data_start = w.buf.size();
    uint64_t cur = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.buf.resize(data_start + static_cast<std::size_t>(cur), std::byte{0});
        w.raw(t.data.data(), t.data.size());
        cur = ((cur + t.data.size() + 31u) / 32u) * 32u;
    }
    w.write_to(path);
}

void test_key_parsing_and_helpers() {
    SEPPIA_TEST_EQ(lora::strip_prefixes("base_model.model.model.language_model.layers.0.self_attn.q_proj"),
                   std::string_view("layers.0.self_attn.q_proj"));
    SEPPIA_TEST_EQ(lora::strip_prefixes("blk.0.attn_q.weight"),
                   std::string_view("blk.0.attn_q.weight"));

    const auto peft_a = lora::parse_adapter_key("base_model.model.layers.0.self_attn.q_proj.lora_A.weight");
    SEPPIA_TEST_CHECK(peft_a.has_value());
    SEPPIA_TEST_EQ(peft_a->stem, std::string_view("base_model.model.layers.0.self_attn.q_proj"));
    SEPPIA_TEST_CHECK(peft_a->role == lora::KeyRole::lora_down);

    const auto named_peft = lora::parse_adapter_key("layers.0.self_attn.v_proj.lora_B.default.weight");
    SEPPIA_TEST_CHECK(named_peft.has_value());
    SEPPIA_TEST_EQ(named_peft->stem, std::string_view("layers.0.self_attn.v_proj"));
    SEPPIA_TEST_EQ(named_peft->adapter_name, std::string_view("default"));
    SEPPIA_TEST_CHECK(named_peft->role == lora::KeyRole::lora_up);

    const auto kohya = lora::parse_adapter_key("lora_unet_blocks_0_proj.lora_up.weight");
    SEPPIA_TEST_CHECK(kohya.has_value());
    SEPPIA_TEST_CHECK(kohya->role == lora::KeyRole::lora_up);

    const auto lokr = lora::parse_adapter_key("blk.0.proj.lokr_w2");
    SEPPIA_TEST_CHECK(lokr.has_value() && lokr->role == lora::KeyRole::lokr_w2);

    const auto loha = lora::parse_adapter_key("blk.0.proj.hada_w1_a");
    SEPPIA_TEST_CHECK(loha.has_value() && loha->role == lora::KeyRole::hada_w1_a);

    SEPPIA_TEST_CHECK(lora::seed_of("blk.0.attn_q.weight") != lora::seed_of("blk.1.attn_q.weight"));
}

void test_peft_safetensors_and_config() {
    test::TempDir tmp("seppia_lora_peft");
    const std::filesystem::path dir = tmp.child("peft_dir");
    std::filesystem::create_directories(dir);

    const std::vector<float> a_vals(static_cast<std::size_t>(2 * 8), 0.25f);
    const std::vector<float> b_vals(static_cast<std::size_t>(4 * 2), 0.5f);
    const auto a_bytes = to_bytes(a_vals);
    const auto b_bytes = to_bytes(b_vals);

    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
         weights::Storage::f32, {2, 8}, a_bytes},
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
         weights::Storage::f32, {4, 2}, b_bytes},
    };
    weights::safetensors::write_file(dir / "adapter_model.safetensors", tensors);
    test::write_text_file(dir / "adapter_config.json",
                          R"({"r": 2, "lora_alpha": 8, "use_rslora": false})");

    const std::vector<lora::Linear> linears = {
        {"blk.0.attn_qkv.weight", 12, 8},
    };
    lora::AliasTable aliases{};
    aliases.exact_aliases["layers.0.self_attn.q_proj"] =
        lora::Alias{"blk.0.attn_qkv.weight", 4, false};

    const lora::File files[] = {{dir, 0.5f}};
    const lora::Stack st = lora::open(files, linears, &aliases);
    SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    SEPPIA_TEST_EQ(st.stats[0].skipped_tensors, std::size_t{0});
    SEPPIA_TEST_CHECK(lora::active_linear(st, "blk.0.attn_qkv.weight") != nullptr);

    const lora::HostFactors hf = lora::read_host(st, "blk.0.attn_qkv.weight");
    SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
    const lora::Factors& f = hf.items[0];
    SEPPIA_TEST_CHECK(f.kind == lora::AdapterKind::lora);
    SEPPIA_TEST_EQ(f.row_offset, 4);
    SEPPIA_TEST_EQ(f.out_rows, 4);
    SEPPIA_TEST_EQ(f.lora.rank, 8);
    SEPPIA_TEST_NEAR(f.alpha_scale, 4.0f, 1e-6f);
    SEPPIA_TEST_NEAR(f.scale, 2.0f, 1e-6f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.a[0]), 0.25f, 1e-3f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.a[2 * 8]), 0.0f, 1e-6f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.b[0]), 0.5f, 1e-3f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.b[2]), 0.0f, 1e-6f);

    std::vector<lora::Factors> sliced;
    SEPPIA_TEST_CHECK(lora::try_slice_factors(hf.items, 4, 2, sliced));
    SEPPIA_TEST_EQ(sliced.size(), std::size_t{1});
    SEPPIA_TEST_EQ(sliced[0].row_offset, 0);
    SEPPIA_TEST_EQ(sliced[0].out_rows, 2);

    const lora::Factors rebased = lora::rebase(f, 0x1000, 0x2000);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(rebased.lora.a) -
                       reinterpret_cast<std::uintptr_t>(f.lora.a),
                   std::uintptr_t{0x1000});
    SEPPIA_TEST_CHECK(lora::hash(f) != lora::hash(rebased));
}

void test_kohya_kron_diff_and_bias() {
    test::TempDir tmp("seppia_lora_kohya");
    const std::filesystem::path p = tmp.child("kohya.safetensors");

    const std::vector<float> a_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const std::vector<float> b_vals = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> alpha_val = {4.0f};
    const std::vector<float> w1_vals = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> w2_vals = {0.5f, -0.5f, 1.0f, -1.0f, 0.25f, 0.75f, -0.25f, -0.75f};
    const std::vector<float> diff_b_vals = {1.0f, 2.0f, 3.0f, 4.0f};

    const auto a_b = to_bf16_bytes(a_vals);
    const auto b_b = to_bf16_bytes(b_vals);
    const auto alpha_b = to_bytes(alpha_val);
    const auto w1_b = to_bf16_bytes(w1_vals);
    const auto w2_b = to_bf16_bytes(w2_vals);
    const auto db_b = to_bytes(diff_b_vals);

    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"lora_unet_blk_0_p0.lora_down.weight", weights::Storage::bf16, {1, 8}, a_b},
        {"lora_unet_blk_0_p0.lora_up.weight", weights::Storage::bf16, {4, 1}, b_b},
        {"lora_unet_blk_0_p0.alpha", weights::Storage::f32, {}, alpha_b},
        {"blk.0.p1.lokr_w1", weights::Storage::bf16, {2, 2}, w1_b},
        {"blk.0.p1.lokr_w2", weights::Storage::bf16, {2, 4}, w2_b},
        {"blk.0.p0.diff_b", weights::Storage::f32, {4}, db_b},
    };
    weights::safetensors::write_file(p, tensors);

    const std::vector<lora::Linear> linears = {
        {"blk.0.p0", 4, 8, 0, true},
        {"blk.0.p1", 4, 8, 0, false},
    };
    const lora::File files[] = {{p, 0.5f}};
    const lora::Stack st = lora::open(files, linears);
    SEPPIA_TEST_CHECK(lora::active_linear(st, "blk.0.p0") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(st, "blk.0.p1") != nullptr);
    SEPPIA_TEST_CHECK(lora::has_bias_entries(st, "blk.0.p0"));

    const lora::HostFactors h0 = lora::read_host(st, "blk.0.p0");
    SEPPIA_TEST_EQ(h0.items.size(), std::size_t{1});
    SEPPIA_TEST_NEAR(h0.items[0].scale, 2.0f, 1e-6f);

    const lora::HostFactors h1 = lora::read_host(st, "blk.0.p1");
    SEPPIA_TEST_EQ(h1.items.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(h1.items[0].kind == lora::AdapterKind::kron);
    SEPPIA_TEST_EQ(h1.items[0].kron.r1, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.c1, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.r2, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.c2, 4);

    std::vector<float> bias = {10.0f, 20.0f, 30.0f, 40.0f};
    lora::fold_bias(st, "blk.0.p0", bias);
    SEPPIA_TEST_NEAR(bias[0], 10.5f, 1e-6f);
    SEPPIA_TEST_NEAR(bias[3], 42.0f, 1e-6f);
}

void test_gguf_rank1_1d_and_stacking() {
    test::TempDir tmp("seppia_lora_gguf");
    const std::filesystem::path g1 = tmp.child("r1.gguf");
    const std::filesystem::path g2 = tmp.child("r2.gguf");

    const std::vector<float> a1(8, 0.5f);
    const std::vector<float> b1(4, 1.0f);
    write_gguf_lora(g1, "test_arch", 4.0f,
                    {
                        {"blk.0.attn_qkv.weight.lora_a", {8}, 0, to_bytes(a1)},
                        {"blk.0.attn_qkv.weight.lora_b", {1, 4}, 0, to_bytes(b1)},
                    });

    const std::vector<float> a2(static_cast<std::size_t>(8 * 2), 0.25f);
    const std::vector<float> b2(static_cast<std::size_t>(2 * 4), -0.5f);
    write_gguf_lora(g2, "test_arch", 0.0f,
                    {
                        {"blk.0.attn_gate.weight.lora_a", {8, 2}, 0, to_bytes(a2)},
                        {"blk.0.attn_gate.weight.lora_b", {2, 4}, 0, to_bytes(b2)},
                    });

    const std::vector<lora::Linear> linears = {
        {"blk.0.attn_qkv_gate.weight", 8, 8},
    };
    lora::AliasTable aliases{};
    aliases.expected_arch = "test_arch";
    aliases.exact_aliases["blk.0.attn_qkv.weight"] =
        lora::Alias{"blk.0.attn_qkv_gate.weight", 0, false};
    aliases.exact_aliases["blk.0.attn_gate.weight"] =
        lora::Alias{"blk.0.attn_qkv_gate.weight", 4, false};

    const lora::File files[] = {
        {g1, 0.5f},
        {g2, 0.75f},
    };
    const lora::Stack st = lora::open(files, linears, &aliases);
    SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    SEPPIA_TEST_EQ(st.stats[1].matched_adapters, std::size_t{1});
    const lora::HostFactors hf = lora::read_host(st, "blk.0.attn_qkv_gate.weight");
    SEPPIA_TEST_EQ(hf.items.size(), std::size_t{2});
    SEPPIA_TEST_EQ(hf.items[0].row_offset, 0);
    SEPPIA_TEST_EQ(hf.items[0].out_rows, 4);
    SEPPIA_TEST_NEAR(hf.items[0].scale, 2.0f, 1e-6f);
    SEPPIA_TEST_EQ(hf.items[1].row_offset, 4);
    SEPPIA_TEST_EQ(hf.items[1].out_rows, 4);
    SEPPIA_TEST_NEAR(hf.items[1].scale, 0.75f, 1e-6f);

    lora::AliasTable bad_arch = aliases;
    bad_arch.expected_arch = "other_arch";
    SEPPIA_TEST_THROWS((void)lora::open(files, linears, &bad_arch), std::runtime_error);

    const lora::Stack dynamic = lora::open(files, linears, &aliases, true);
    std::size_t factor_values = 0;
    for (const std::size_t file : {std::size_t{0}, std::size_t{1}}) {
        const auto low = lora::read_low_rank(dynamic, file, "blk.0.attn_qkv_gate.weight", 9);
        SEPPIA_TEST_EQ(low.down.size(), static_cast<std::size_t>(low.rank * 8));
        SEPPIA_TEST_EQ(low.up.size(), static_cast<std::size_t>(9 * low.rank));
        factor_values += static_cast<std::size_t>(low.rank) * (8 + 8);
        for (int row = 0; row < 9; ++row) {
            float delta = 0.0f;
            for (int r = 0; r < low.rank; ++r) {
                delta += low.up[static_cast<std::size_t>(row * low.rank + r)] *
                         low.down[static_cast<std::size_t>(r * 8)];
            }
            const float want = file == 0 ? (row < 4 ? 1.0f : 0.0f)
                                         : (row >= 4 && row < 8 ? -0.1875f : 0.0f);
            SEPPIA_TEST_NEAR(delta, want, 1e-6f);
        }
    }
    SEPPIA_TEST_EQ(lora::factor_layout(dynamic).resident_bytes,
                   factor_values * sizeof(uint16_t));
    SEPPIA_TEST_THROWS((void)lora::read_low_rank(dynamic, 1, "blk.0.attn_qkv_gate.weight", 7),
                       std::runtime_error);

    lora::AliasTable exact_rows = aliases;
    exact_rows.exact_aliases["blk.0.attn_gate.weight"] = {"blk.0.attn_qkv_gate.weight", 4, false, 3};
    SEPPIA_TEST_THROWS((void)lora::open(std::span(files).last(1), linears, &exact_rows, true),
                       std::runtime_error);
    const auto full = tmp.child("full.gguf");
    write_gguf_lora(full, "test_arch", 0.0f,
                    {
                        {"blk.0.attn_gate.weight.lora_a", {8, 2}, 0, to_bytes(a2)},
                        {"blk.0.attn_gate.weight.lora_b", {2, 4}, 0, to_bytes(b2)},
                        {"blk.0.attn_qkv_gate.weight", {8, 8}, 0, to_bytes(std::vector<float>(64))},
                    });
    for (const bool is_dynamic : {false, true}) {
        const lora::File file{full, 1.0f};
        SEPPIA_TEST_EQ(lora::open({&file, 1}, linears, &aliases, is_dynamic).stats[0].skipped_tensors,
                       std::size_t{is_dynamic});
    }
}

void test_invalid_inputs_rejected() {
    test::TempDir tmp("seppia_lora_invalid");
    const std::filesystem::path bad_shape = tmp.child("bad_shape.gguf");
    const std::vector<float> a_bad(16, 1.0f);
    const std::vector<float> b_bad(12, 1.0f);
    write_gguf_lora(bad_shape, "test_arch", 1.0f,
                    {
                        {"blk.0.w.lora_a", {8, 2}, 0, to_bytes(a_bad)},
                        {"blk.0.w.lora_b", {3, 4}, 0, to_bytes(b_bad)},
                    });

    const std::vector<lora::Linear> linears = {{"blk.0.w", 4, 8}};
    const lora::File f_bad[] = {{bad_shape, 1.0f}};
    SEPPIA_TEST_THROWS((void)lora::open(f_bad, linears), std::runtime_error);

    const lora::File f_nan[] = {{bad_shape, std::numeric_limits<float>::quiet_NaN()}};
    SEPPIA_TEST_THROWS((void)lora::open(f_nan, linears), std::runtime_error);
}

void write_standalone_lora(const std::filesystem::path& path,
                           const weights::safetensors::StringMap<std::string>& metadata,
                           std::optional<float> tensor_alpha = std::nullopt) {
    const auto a_bytes = to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(2 * 8), 0.25f));
    const auto b_bytes = to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(4 * 2), 0.5f));
    std::vector<std::byte> alpha_bytes;

    std::vector<weights::safetensors::WriteTensor> tensors = {
        {"layers.0.self_attn.q_proj.lora_A", weights::Storage::bf16, {2, 8}, a_bytes},
        {"layers.0.self_attn.q_proj.lora_B", weights::Storage::bf16, {4, 2}, b_bytes},
    };
    if (tensor_alpha.has_value()) {
        alpha_bytes = to_bytes({*tensor_alpha});
        tensors.push_back(
            {"layers.0.self_attn.q_proj.alpha", weights::Storage::f32, {}, alpha_bytes});
    }
    weights::safetensors::write_file(path, tensors, metadata);
}

template <class Fn>
void expect_throws_containing(Fn&& fn, std::string_view needle) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        SEPPIA_TEST_CHECK(std::string_view(e.what()).find(needle) != std::string_view::npos);
        return;
    }
    SEPPIA_TEST_CHECK(false);
}

void check_open_scale(const std::filesystem::path& path, float expected_alpha_scale,
                      float strength = 1.0f) {
    const lora::Linear linears[] = {{"layers.0.self_attn.q_proj.weight", 4, 8}};
    const lora::File files[] = {{path, strength}};
    const lora::Stack st = lora::open(files, linears);
    SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    const lora::HostFactors hf =
        lora::read_host(st, "layers.0.self_attn.q_proj.weight");
    SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
    SEPPIA_TEST_NEAR(hf.items[0].alpha_scale, expected_alpha_scale, 1e-6f);
    SEPPIA_TEST_NEAR(hf.items[0].scale, expected_alpha_scale * strength, 1e-6f);
}

void check_metadata_scale(const std::filesystem::path& path, float expected_alpha_scale,
                          float strength = 1.0f) {
    const weights::safetensors::File map(path);
    SEPPIA_TEST_NEAR(
        lora::resolve_scale(map, path, "layers.0.self_attn.q_proj", "", 2, strength),
        expected_alpha_scale * strength, 1e-6f);
    check_open_scale(path, expected_alpha_scale, strength);
}

void test_metadata_alpha_fallback_and_precedence() {
    test::TempDir tmp("seppia_lora_meta_alpha");

    const std::filesystem::path pilot = tmp.child("pilot_v1.safetensors");
    write_standalone_lora(pilot, {{"format", "pilot_lora_v1"}, {"alpha", "6"}, {"rank", "2"}});
    check_metadata_scale(pilot, 3.0f, 1.0f);
    check_metadata_scale(pilot, 3.0f, 0.5f);

    const std::filesystem::path kohya = tmp.child("kohya_meta.safetensors");
    write_standalone_lora(kohya, {{"ss_network_alpha", "10"}});
    check_metadata_scale(kohya, 5.0f);

    const std::filesystem::path all_three = tmp.child("all_three.safetensors");
    write_standalone_lora(all_three,
                          {{"lora_alpha", "12"}, {"alpha", "6"}, {"ss_network_alpha", "10"}});
    check_metadata_scale(all_three, 6.0f);

    const std::filesystem::path alpha_over_kohya = tmp.child("alpha_over_kohya.safetensors");
    write_standalone_lora(alpha_over_kohya,
                          {{"lora_alpha", ""}, {"alpha", "6"}, {"ss_network_alpha", "10"}});
    check_metadata_scale(alpha_over_kohya, 3.0f);

    const std::filesystem::path tensor_override = tmp.child("tensor_override.safetensors");
    write_standalone_lora(tensor_override, {{"alpha", "6"}}, 14.0f);
    check_metadata_scale(tensor_override, 7.0f);

    const std::filesystem::path cfg_dir = tmp.child("cfg_override_dir");
    std::filesystem::create_directories(cfg_dir);
    write_standalone_lora(cfg_dir / "adapter_model.safetensors", {{"alpha", "6"}});
    test::write_text_file(cfg_dir / "adapter_config.json",
                          R"({"r": 2, "lora_alpha": 16, "use_rslora": false})");
    check_open_scale(cfg_dir, 8.0f);
}

void test_invalid_metadata_alpha_rejected() {
    test::TempDir tmp("seppia_lora_meta_alpha_invalid");
    const lora::Linear linears[] = {{"layers.0.self_attn.q_proj.weight", 4, 8}};

    static constexpr std::string_view k_bad_vals[] = {"not_a_number", "NaN", "inf", "6abc"};
    int idx = 0;
    for (const std::string_view bad : k_bad_vals) {
        const std::filesystem::path p = tmp.child("bad_alpha_" + std::to_string(idx++) + ".safetensors");
        write_standalone_lora(p, {{"alpha", std::string(bad)}});
        const weights::safetensors::File map(p);
        expect_throws_containing(
            [&] { (void)lora::resolve_scale(map, p, "layers.0.self_attn.q_proj", "", 2, 1.0f); },
            "__metadata__.alpha");
        const lora::File files[] = {{p, 1.0f}};
        expect_throws_containing([&] { (void)lora::open(files, linears); }, "__metadata__.alpha");
    }

    const std::filesystem::path bad_primary = tmp.child("bad_primary.safetensors");
    write_standalone_lora(bad_primary, {{"lora_alpha", "bad"}, {"alpha", "6"}});
    const lora::File primary_files[] = {{bad_primary, 1.0f}};
    expect_throws_containing([&] { (void)lora::open(primary_files, linears); },
                             "__metadata__.lora_alpha");

    const std::filesystem::path bad_kohya = tmp.child("bad_kohya.safetensors");
    write_standalone_lora(bad_kohya, {{"ss_network_alpha", "NaN"}});
    const lora::File kohya_files[] = {{bad_kohya, 1.0f}};
    expect_throws_containing([&] { (void)lora::open(kohya_files, linears); },
                             "__metadata__.ss_network_alpha");
}

void test_verify_all_applied() {
    test::TempDir tmp("seppia_lora_verify_applied");
    const std::filesystem::path p = tmp.child("multi.safetensors");
    const auto a_bytes = to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(2 * 8), 0.25f));
    const auto b_bytes = to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(4 * 2), 0.5f));
    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"layers.3.self_attn.q_proj.lora_A.weight", weights::Storage::bf16, {2, 8}, a_bytes},
        {"layers.3.self_attn.q_proj.lora_B.weight", weights::Storage::bf16, {4, 2}, b_bytes},
        {"layers.3.mlp.shared_expert.down_proj.lora_A.weight", weights::Storage::bf16, {2, 8},
         a_bytes},
        {"layers.3.mlp.shared_expert.down_proj.lora_B.weight", weights::Storage::bf16, {4, 2},
         b_bytes},
    };
    weights::safetensors::write_file(p, tensors, {{"alpha", "2"}});

    const lora::Linear linears[] = {
        {"model.language_model.layers.3.self_attn.q_proj.weight", 4, 8},
        {"model.language_model.layers.3.mlp.shared_expert.down_proj.weight", 4, 8},
    };
    const lora::File files[] = {{p, 1.0f}};
    const lora::Stack st = lora::open(files, linears);
    const auto targets = lora::matched_targets(st);
    SEPPIA_TEST_EQ(targets.size(), std::size_t{2});

    std::unordered_set<std::string> applied;
    applied.insert(
        std::string(lora::strip_prefixes("model.language_model.layers.3.self_attn.q_proj.weight")));
    expect_throws_containing(
        [&] { lora::verify_all_applied(st, applied, "qwen35 load"); },
        "layers.3.mlp.shared_expert.down_proj.weight");

    applied.insert(std::string(
        lora::strip_prefixes("model.language_model.layers.3.mlp.shared_expert.down_proj.weight")));
    lora::verify_all_applied(st, applied, "qwen35 load");
}

void test_zero_delta_lora_noop() {
    test::TempDir tmp("seppia_lora_zero_delta");
    const std::filesystem::path p = tmp.child("zero_delta.safetensors");

    const auto nz_a_f32 = to_bytes(std::vector<float>(static_cast<std::size_t>(2 * 8), 0.25f));
    const auto nz_b_f32 = to_bytes(std::vector<float>(static_cast<std::size_t>(4 * 2), 0.5f));
    const auto zero_b_neg_f32 =
        to_bytes(std::vector<float>(static_cast<std::size_t>(4 * 2), -0.0f));
    const auto zero_a_pos_bf16 =
        to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(2 * 8), 0.0f));
    const auto zero_b_neg_bf16 =
        to_bf16_bytes(std::vector<float>(static_cast<std::size_t>(4 * 2), -0.0f));
    const auto zero_diff_f16 = [&] {
        std::vector<uint16_t> raw(static_cast<std::size_t>(4 * 8), uint16_t{0x8000u});
        std::vector<std::byte> out(raw.size() * sizeof(uint16_t));
        std::memcpy(out.data(), raw.data(), out.size());
        return out;
    }();
    const auto dora_scale = to_bytes(std::vector<float>(4, 1.25f));

    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"layers.0.self_attn.q_proj.lora_A.weight", weights::Storage::f32, {2, 8}, nz_a_f32},
        {"layers.0.self_attn.q_proj.lora_B.weight", weights::Storage::f32, {4, 2}, zero_b_neg_f32},
        {"layers.0.self_attn.k_proj.lora_A.weight", weights::Storage::bf16, {2, 8}, zero_a_pos_bf16},
        {"layers.0.self_attn.k_proj.lora_B.weight", weights::Storage::f32, {4, 2}, nz_b_f32},
        {"layers.0.self_attn.v_proj.diff", weights::Storage::f16, {4, 8}, zero_diff_f16},
        {"layers.0.self_attn.o_proj.lora_A.weight", weights::Storage::f32, {2, 8}, nz_a_f32},
        {"layers.0.self_attn.o_proj.lora_B.weight", weights::Storage::bf16, {4, 2}, zero_b_neg_bf16},
        {"layers.0.self_attn.o_proj.dora_scale", weights::Storage::f32, {4}, dora_scale},
        {"layers.1.self_attn.q_proj.lora_A.weight", weights::Storage::f32, {2, 8}, nz_a_f32},
        {"layers.1.self_attn.q_proj.lora_B.weight", weights::Storage::f32, {4, 2}, nz_b_f32},
        {"layers.1.self_attn.k_proj.lora_A.weight", weights::Storage::f32, {2, 8}, nz_a_f32},
        {"layers.1.self_attn.k_proj.lora_B.weight", weights::Storage::f32, {4, 2}, zero_b_neg_f32},
    };
    weights::safetensors::write_file(p, tensors, {{"alpha", "2"}});

    const lora::Linear linears[] = {
        {"layers.0.self_attn.q_proj.weight", 4, 8},
        {"layers.0.self_attn.k_proj.weight", 4, 8},
        {"layers.0.self_attn.v_proj.weight", 4, 8},
        {"layers.0.self_attn.o_proj.weight", 4, 8},
        {"layers.1.self_attn.qkv_proj.weight", 8, 8},
    };
    lora::AliasTable aliases{};
    aliases.exact_aliases["layers.1.self_attn.q_proj"] =
        lora::Alias{"layers.1.self_attn.qkv_proj.weight", 0, false};
    aliases.exact_aliases["layers.1.self_attn.k_proj"] =
        lora::Alias{"layers.1.self_attn.qkv_proj.weight", 4, false};

    const lora::File files[] = {{p, 1.0f}};
    const lora::Stack st = lora::open(files, linears, &aliases);

    SEPPIA_TEST_CHECK(lora::active_linear(st, "layers.0.self_attn.q_proj.weight") == nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(st, "layers.0.self_attn.k_proj.weight") == nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(st, "layers.0.self_attn.v_proj.weight") == nullptr);
    SEPPIA_TEST_EQ(lora::factor_bytes(st, "layers.0.self_attn.q_proj.weight"),
                   std::size_t{0});
    SEPPIA_TEST_CHECK(lora::active_linear(st, "layers.0.self_attn.o_proj.weight") != nullptr);
    SEPPIA_TEST_CHECK(lora::active_linear(st, "layers.1.self_attn.qkv_proj.weight") != nullptr);
    SEPPIA_TEST_THROWS((void)lora::open(files, linears, &aliases, true), std::runtime_error);

    const lora::HostFactors qkv_hf =
        lora::read_host(st, "layers.1.self_attn.qkv_proj.weight");
    SEPPIA_TEST_EQ(qkv_hf.items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(qkv_hf.items[0].row_offset, 0);

    const auto targets = lora::matched_targets(st);
    SEPPIA_TEST_EQ(targets.size(), std::size_t{2});
    std::unordered_set<std::string> applied = {
        "layers.0.self_attn.o_proj.weight",
        "layers.1.self_attn.qkv_proj.weight",
    };
    lora::verify_all_applied(st, applied, "zero_delta_noop");
}

void test_hash_files_includes_sibling_adapter_config() {
    test::TempDir tmp("seppia_lora_hash_cfg");
    const std::filesystem::path dir = tmp.child("peft");
    std::filesystem::create_directories(dir);
    const std::filesystem::path st_file = dir / "adapter_model.safetensors";
    const std::filesystem::path cfg_file = dir / "adapter_config.json";
    write_standalone_lora(st_file, {});

    const std::array<lora::File, 1> dir_files = {{{dir, 1.0f}}};
    const std::array<lora::File, 1> direct_files = {{{st_file, 1.0f}}};

    const uint64_t h_no_cfg_dir = lora::hash_files(42u, dir_files);
    const uint64_t h_no_cfg_file = lora::hash_files(42u, direct_files);
    SEPPIA_TEST_CHECK(h_no_cfg_dir != 0);
    SEPPIA_TEST_CHECK(h_no_cfg_file != 0);

    test::write_text_file(cfg_file, R"({"r": 2, "lora_alpha": 8, "use_rslora": false})");
    const uint64_t h_a8_dir = lora::hash_files(42u, dir_files);
    const uint64_t h_a8_file = lora::hash_files(42u, direct_files);
    SEPPIA_TEST_CHECK(h_a8_dir != h_no_cfg_dir);
    SEPPIA_TEST_CHECK(h_a8_file != h_no_cfg_file);

    test::write_text_file(cfg_file, R"({"r": 2, "lora_alpha": 16, "use_rslora": false})");
    const uint64_t h_a16 = lora::hash_files(42u, direct_files);
    SEPPIA_TEST_CHECK(h_a16 != h_a8_file);

    test::write_text_file(cfg_file, R"({"r": 2, "lora_alpha": 16, "use_rslora": true})");
    const uint64_t h_rslora = lora::hash_files(42u, direct_files);
    SEPPIA_TEST_CHECK(h_rslora != h_a16);

    test::write_text_file(
        cfg_file,
        R"({"r": 2, "lora_alpha": 16, "use_rslora": true, "alpha_pattern": {"q_proj": 32}})");
    const uint64_t h_pat = lora::hash_files(42u, direct_files);
    SEPPIA_TEST_CHECK(h_pat != h_rslora);
}

void test_gguf_rank_gt1_singleton_row_and_has_weight_stem() {
    test::TempDir tmp("seppia_lora_709_707");
    const std::filesystem::path g_r8_1 = tmp.child("rank8_rows1.gguf");
    const std::vector<float> a_vals(16 * 8, 0.25f);
    const std::vector<float> b_vals(8 * 1, 0.5f);
    write_gguf_lora(g_r8_1, "qwen4exp", 8.0f,
                    {
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_a", {16, 8}, 0, to_bytes(a_vals)},
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_b", {8, 1}, 0, to_bytes(b_vals)},
                    });

    const std::vector<lora::Linear> linears = {{"blk.0.ffn_gate_inp_shexp.weight", 1, 16}};
    {
        const lora::File files[] = {{g_r8_1, 1.0f}};
        const lora::Stack st = lora::open(files, linears);
        SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
        const lora::HostFactors hf = lora::read_host(st, "blk.0.ffn_gate_inp_shexp.weight");
        SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
        SEPPIA_TEST_EQ(hf.items[0].out_rows, 1);
        SEPPIA_TEST_EQ(hf.items[0].lora.rank, 8);
    }

    const std::filesystem::path g_r8_1_3d = tmp.child("rank8_rows1_3d.gguf");
    write_gguf_lora(g_r8_1_3d, "qwen4exp", 8.0f,
                    {
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_a", {16, 8, 1}, 0, to_bytes(a_vals)},
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_b", {8, 1, 1}, 0, to_bytes(b_vals)},
                    });
    {
        const lora::File files[] = {{g_r8_1_3d, 1.0f}};
        const lora::Stack st = lora::open(files, linears);
        SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
        const lora::HostFactors hf = lora::read_host(st, "blk.0.ffn_gate_inp_shexp.weight");
        SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
        SEPPIA_TEST_EQ(hf.items[0].out_rows, 1);
        SEPPIA_TEST_EQ(hf.items[0].lora.rank, 8);
    }

    const std::filesystem::path g_r1_1 = tmp.child("rank1_rows1.gguf");
    const std::vector<float> a_r1(16, 0.25f);
    const std::vector<float> b_r1(1, 0.5f);
    write_gguf_lora(g_r1_1, "qwen4exp", 1.0f,
                    {
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_a", {16, 1}, 0, to_bytes(a_r1)},
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_b", {1, 1}, 0, to_bytes(b_r1)},
                    });
    {
        const lora::File files[] = {{g_r1_1, 1.0f}};
        const lora::Stack st = lora::open(files, linears);
        SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    }

    const std::filesystem::path g_bad_1d = tmp.child("bad_rank8_1d.gguf");
    write_gguf_lora(g_bad_1d, "qwen4exp", 8.0f,
                    {
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_a", {16, 8}, 0, to_bytes(a_vals)},
                        {"blk.0.ffn_gate_inp_shexp.weight.lora_b", {8}, 0, to_bytes(b_vals)},
                    });
    {
        const lora::File files[] = {{g_bad_1d, 1.0f}};
        SEPPIA_TEST_THROWS((void)lora::open(files, linears), std::runtime_error);
    }

    const std::filesystem::path ckpt_dir = tmp.child("format_agnostic_ckpt");
    std::filesystem::create_directories(ckpt_dir);
    const std::vector<std::byte> z16(32, std::byte{0});
    const std::vector<std::byte> z8(8, std::byte{0});
    const std::vector<std::byte> z4(4, std::byte{0});
    const std::vector<weights::safetensors::WriteTensor> ckpt_tensors = {
        {"model.layers.0.self_attn.q_proj.weight", weights::Storage::bf16, {4, 4}, z16},
        {"model.layers.0.self_attn.k_proj.weight_packed", weights::Storage::u8, {4, 8}, z16},
        {"model.layers.0.self_attn.k_proj.weight_scale", weights::Storage::fp8_e4m3, {4, 1}, z4},
        {"model.layers.0.self_attn.k_proj.weight_global_scale", weights::Storage::f32, {1}, z4},
        {"model.layers.0.self_attn.indexer.index_qk_proj.trellis", weights::Storage::i16,
         {4, 4}, z16},
        {"model.layers.0.self_attn.indexer.index_qk_proj.suh", weights::Storage::f16, {4}, z8},
        {"model.layers.0.self_attn.indexer.index_qk_proj.svh", weights::Storage::f16, {4}, z8},
    };
    weights::safetensors::write_file(ckpt_dir / "model.safetensors", ckpt_tensors);
    const weights::checkpoint::Bundle bundle(ckpt_dir);
    SEPPIA_TEST_CHECK(weights::has_weight_stem(bundle, "model.layers.0.self_attn.q_proj.weight"));
    SEPPIA_TEST_CHECK(weights::has_weight_stem(bundle, "model.layers.0.self_attn.q_proj"));
    SEPPIA_TEST_CHECK(weights::has_weight_stem(bundle, "model.layers.0.self_attn.k_proj.weight"));
    SEPPIA_TEST_CHECK(weights::has_weight_stem(bundle, "model.layers.0.self_attn.k_proj"));
    SEPPIA_TEST_CHECK(weights::has_weight_stem(
        bundle, "model.layers.0.self_attn.indexer.index_qk_proj.weight"));
    SEPPIA_TEST_CHECK(
        weights::has_weight_stem(bundle, "model.layers.0.self_attn.indexer.index_qk_proj"));
    SEPPIA_TEST_CHECK(
        !weights::has_weight_stem(bundle, "model.layers.0.self_attn.missing_proj.weight"));

    lora::AliasTable tbl{};
    tbl.bundle = &bundle;
    tbl.is_gguf = false;
    tbl.hf_prefix = "model.";
    tbl.num_layers = 1;
    tbl.layer_rules.push_back(lora::LayerAliasRule{
        .alias = "self_attn.indexer.k_proj",
        .gguf_name = "indexer.k_proj.weight",
        .hf_name = "self_attn.indexer.index_qk_proj.weight",
        .fused_name = "self_attn.indexer.index_qk_proj.weight",
        .fused_row_offset = 512,
        .fuse_on_gguf = false,
        .fuse_on_hf = true,
    });
    const auto resolved = tbl.resolve("model.layers.0.self_attn.indexer.k_proj");
    SEPPIA_TEST_CHECK(resolved.has_value());
    SEPPIA_TEST_EQ(resolved->target_key,
                   std::string("model.layers.0.self_attn.indexer.index_qk_proj.weight"));
    SEPPIA_TEST_EQ(resolved->row_offset, 512);
}

}  // namespace

int main() {
    return seppia::test::run("models_lora", [] {
        test_key_parsing_and_helpers();
        test_peft_safetensors_and_config();
        test_kohya_kron_diff_and_bias();
        test_gguf_rank1_1d_and_stacking();
        test_gguf_rank_gt1_singleton_row_and_has_weight_stem();
        test_invalid_inputs_rejected();
        test_metadata_alpha_fallback_and_precedence();
        test_invalid_metadata_alpha_rejected();
        test_verify_all_applied();
        test_zero_delta_lora_noop();
        test_hash_files_includes_sibling_adapter_config();
    });
}
