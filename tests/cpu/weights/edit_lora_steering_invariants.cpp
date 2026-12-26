#include "core/convert.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "edit/edit.h"
#include "gguf_writer.h"
#include "lora/lora.h"
#include "qwen4_chat_fixture.h"
#include "seppia/edit.h"
#include "seppia/model_config.h"
#include "seppia/tier.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "tier/disk.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct AuditReport {
    int checks = 0;
    int failures = 0;
    std::map<std::string, int> bucket_fails;
    std::vector<std::string> samples;

    void check(const char* bucket, bool cond, const std::string& detail = {}) {
        ++checks;
        if (!cond) {
            ++failures;
            ++bucket_fails[bucket];
            if (samples.size() < 24) {
                samples.push_back(std::string("[EDIT/LORA RED] ") + bucket +
                                  (detail.empty() ? "" : (": " + detail)));
            }
        }
    }

    void print() const {
        for (const std::string& s : samples) std::fprintf(stderr, "%s\n", s.c_str());
        for (const auto& [k, v] : bucket_fails) {
            std::fprintf(stderr, "[EDIT/LORA BUCKET RED] %s = %d\n", k.c_str(), v);
        }
        std::fprintf(stderr, "[EDIT/LORA SUMMARY] checks=%d failures=%d\n", checks, failures);
    }
};

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("seppia_edit_lora_" + std::string(tag) + "_" + std::to_string(now));
        fs::create_directories(path);
    }
    ~TempDir() noexcept {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct GgufTensorSpec {
    std::string name;
    uint32_t ggml_type = 0;
    std::vector<int64_t> ne;
    std::vector<std::byte> bytes;
};

void write_cvec_gguf(const fs::path& path, const std::vector<GgufTensorSpec>& tensors) {
    test::GgufWriter w;
    w.header(tensors.size(), 2);
    w.kv_str("general.type", "controlvector");
    w.kv_u32("controlvector.layer_count", 8);
    uint64_t rel_off = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) w.pod<uint64_t>(static_cast<uint64_t>(d));
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(rel_off);
        rel_off = math::align_up(rel_off + t.bytes.size(), std::size_t{32});
    }
    w.pad_to(32);
    for (const GgufTensorSpec& t : tensors) {
        w.raw(t.bytes.data(), t.bytes.size());
        w.pad_to(32);
    }
    w.write_to(path);
}

GgufTensorSpec make_f32_tensor(std::string name, const std::vector<float>& vals) {
    std::vector<std::byte> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    return GgufTensorSpec{std::move(name), 0, {static_cast<int64_t>(vals.size())}, std::move(raw)};
}

void write_gguf_lora(const fs::path& path, float alpha, const std::vector<GgufTensorSpec>& tensors) {
    test::GgufWriter w;
    w.header(tensors.size(), 4);
    w.kv_str("general.type", "adapter");
    w.kv_str("adapter.type", "lora");
    w.kv_str("general.architecture", "qwen3moe");
    w.kv_f32("adapter.lora.alpha", alpha);
    uint64_t rel_off = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) w.pod<uint64_t>(static_cast<uint64_t>(d));
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(rel_off);
        rel_off = math::align_up(rel_off + t.bytes.size(), std::size_t{32});
    }
    w.pad_to(32);
    for (const GgufTensorSpec& t : tensors) {
        w.raw(t.bytes.data(), t.bytes.size());
        w.pad_to(32);
    }
    w.write_to(path);
}

ModelConfig make_small_cfg(int hidden = 64, int layers = 4) {
    ModelConfig cfg = ModelConfig::inkling2_mini();
    cfg.hidden = hidden;
    cfg.num_layers = layers;
    cfg.num_visits = layers;
    return cfg;
}

void test_zero_scale_identity_and_kv_cache_isolation(AuditReport& rep) {
    TempDir td("iso");
    const ModelConfig cfg = make_small_cfg(64, 4);

    std::vector<GgufTensorSpec> vecs;
    for (int l = 0; l < 4; ++l) {
        std::vector<float> v(64, 0.25f * static_cast<float>(l + 1));
        vecs.push_back(make_f32_tensor("direction." + std::to_string(l + 1), v));
    }
    const fs::path cvec_path = td.path / "steer_a.gguf";
    write_cvec_gguf(cvec_path, vecs);

    const edit::ParsedPlan base = edit::parse(edit::Settings{}, cfg);
    edit::Settings zero_s{};
    zero_s.control_vectors.push_back({cvec_path, 0.0f});
    const edit::ParsedPlan zero_p = edit::parse(zero_s, cfg);
    rep.check("ctrlvec_zero_scale_matches_base_kind", zero_p.kind == edit::Kind::none);
    rep.check("ctrlvec_zero_scale_matches_base_hash", zero_p.hash == base.hash);

    edit::Settings pos_s{};
    pos_s.control_vectors.push_back({cvec_path, 1.5f});
    const edit::ParsedPlan pos_p = edit::parse(pos_s, cfg);

    edit::Settings neg_s{};
    neg_s.control_vectors.push_back({cvec_path, -1.5f});
    const edit::ParsedPlan neg_p = edit::parse(neg_s, cfg);

    edit::Settings range_s{};
    range_s.control_vectors.push_back({cvec_path, 1.5f});
    range_s.control_layer_start = 1;
    range_s.control_layer_end = 2;
    const edit::ParsedPlan range_p = edit::parse(range_s, cfg);

    rep.check("ctrlvec_pos_active", pos_p.kind != edit::Kind::none && pos_p.hash != 0);
    rep.check("ctrlvec_pos_ne_base", pos_p.hash != base.hash);
    rep.check("ctrlvec_pos_ne_neg", pos_p.hash != neg_p.hash);
    rep.check("ctrlvec_layer_range_distinct_hash", pos_p.hash != range_p.hash);

    const fs::path lora_a = td.path / "lora_a.gguf";
    const fs::path lora_b = td.path / "lora_b.gguf";
    {
        std::vector<float> a_w(64 * 4, 0.1f);
        std::vector<float> b_w(64 * 4, 0.2f);
        std::vector<std::byte> a_raw(a_w.size() * sizeof(float));
        std::vector<std::byte> b_raw(b_w.size() * sizeof(float));
        std::memcpy(a_raw.data(), a_w.data(), a_raw.size());
        std::memcpy(b_raw.data(), b_w.data(), b_raw.size());
        write_gguf_lora(lora_a, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 4}, a_raw},
                         {"blk.0.attn_q.weight.lora_b", 0, {4, 64}, b_raw}});
        b_w[0] = 0.9f;
        std::memcpy(b_raw.data(), b_w.data(), b_raw.size());
        write_gguf_lora(lora_b, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 4}, a_raw},
                         {"blk.0.attn_q.weight.lora_b", 0, {4, 64}, b_raw}});
    }

    const uint64_t seed = 0x12345678ULL;
    const std::array<std::pair<fs::path, float>, 1> l_a0{{{lora_a, 0.0f}}};
    const std::array<std::pair<fs::path, float>, 1> l_a1{{{lora_a, 1.0f}}};
    const std::array<std::pair<fs::path, float>, 1> l_a_half{{{lora_a, 0.5f}}};
    const std::array<std::pair<fs::path, float>, 1> l_b1{{{lora_b, 1.0f}}};

    const uint64_t h_base = lora::hash_files(seed, {});
    const uint64_t h_a0 = lora::hash_files(seed, l_a0);
    const std::array<std::pair<fs::path, float>, 1> l_a_neg0{{{lora_a, -0.0f}}};
    const uint64_t h_a_neg0 = lora::hash_files(seed, l_a_neg0);
    const uint64_t h_a1 = lora::hash_files(seed, l_a1);
    const uint64_t h_ah = lora::hash_files(seed, l_a_half);
    const uint64_t h_b1 = lora::hash_files(seed, l_b1);
    const std::array<std::pair<fs::path, float>, 2> l_ab{{{lora_a, 1.0f}, {lora_b, 0.5f}}};
    const std::array<std::pair<fs::path, float>, 2> l_ba{{{lora_b, 0.5f}, {lora_a, 1.0f}}};
    const uint64_t h_ab = lora::hash_files(seed, l_ab);
    const uint64_t h_ba = lora::hash_files(seed, l_ba);

    rep.check("lora_zero_scale_hash_equals_base", h_a0 == h_base,
              "h_a0=" + std::to_string(h_a0) + " h_base=" + std::to_string(h_base));
    rep.check("lora_neg_zero_scale_hash_equals_pos_zero", h_a_neg0 == h_a0,
              "h_a_neg0=" + std::to_string(h_a_neg0) + " h_a0=" + std::to_string(h_a0));
    rep.check("lora_a1_ne_base", h_a1 != h_base);
    rep.check("lora_scale_half_ne_one", h_ah != h_a1);
    rep.check("lora_b_ne_a", h_b1 != h_a1);
    rep.check("lora_order_sensitive", h_ab != h_ba);

    {
        const fs::path overwrite_st = td.path / "same_size_overwrite.safetensors";
        const std::vector<float> v1(64 * 4, 0.1f);
        const std::vector<float> v2(64 * 4, 0.9f);
        const auto b1 = std::as_bytes(std::span<const float>(v1));
        const auto b2 = std::as_bytes(std::span<const float>(v2));
        const std::vector<safetensors::WriteTensor> t1 = {
            {"blk.0.attn_q.lora_A.weight", weights::Storage::f32, {4, 64}, b1},
            {"blk.0.attn_q.lora_B.weight", weights::Storage::f32, {64, 4}, b1},
        };
        safetensors::write_file(overwrite_st, t1);
        const auto sz1 = fs::file_size(overwrite_st);
        const auto mtime1 = fs::last_write_time(overwrite_st);
        const std::array<std::pair<fs::path, float>, 1> ov{{{overwrite_st, 1.0f}}};
        const uint64_t h_before = lora::hash_files(seed, ov);

        const std::vector<safetensors::WriteTensor> t2 = {
            {"blk.0.attn_q.lora_A.weight", weights::Storage::f32, {4, 64}, b2},
            {"blk.0.attn_q.lora_B.weight", weights::Storage::f32, {64, 4}, b2},
        };
        safetensors::write_file(overwrite_st, t2);
        fs::last_write_time(overwrite_st, mtime1);
        const auto sz2 = fs::file_size(overwrite_st);
        const uint64_t h_after = lora::hash_files(seed, ov);
        rep.check("lora_same_size_same_mtime_overwrite_changes_hash",
                  sz1 == sz2 && h_after != h_before,
                  "sz1=" + std::to_string(sz1) + " sz2=" + std::to_string(sz2) +
                      " h_before=" + std::to_string(h_before) +
                      " h_after=" + std::to_string(h_after));
    }

    const fs::path kv_dir = td.path / "kv";
    fs::create_directories(kv_dir);
    tier::Fingerprint fp_base{};
    fp_base.model_hash = h_base;
    fp_base.edit_hash = base.hash;

    tier::Fingerprint fp_pos = fp_base;
    fp_pos.edit_hash = pos_p.hash;

    tier::Fingerprint fp_lora = fp_base;
    fp_lora.model_hash = h_a1;

    std::vector<int32_t> prompt(128, 42);
    const std::vector<std::byte> blob(2048, std::byte{0x33});
    {
        auto s_base = tier::disk::open(kv_dir, std::size_t{4} << 20, fp_base);
        tier::Entry e{};
        e.tokens = prompt;
        rep.check("kv_park_base_ok", tier::disk::put(*s_base, e, blob).has_value());
        rep.check("kv_hit_same_fp", s_base->find_prefix(prompt, 16).has_value());
    }
    {
        auto s_pos = tier::disk::open(kv_dir, std::size_t{4} << 20, fp_pos);
        rep.check("kv_isolated_from_steered_fp", !s_pos->find_prefix(prompt, 16).has_value());
    }
    {
        auto s_lora = tier::disk::open(kv_dir, std::size_t{4} << 20, fp_lora);
        rep.check("kv_isolated_from_lora_fp", !s_lora->find_prefix(prompt, 16).has_value());
    }
}

void test_corrupt_lora_and_ctrlvec_adversarial_torture(AuditReport& rep) {
    TempDir td("corrupt");
    const ModelConfig cfg = make_small_cfg(64, 4);
    const std::array<lora::Linear, 1> linears = {
        lora::Linear{"blk.0.attn_q.weight", 64, 64, 64, false, 0}};

    auto expect_edit_throws = [&](const char* label, const edit::Settings& s) {
        bool threw = false;
        try {
            (void)edit::parse(s, cfg);
        } catch (const std::exception&) {
            threw = true;
        }
        rep.check("corrupt_ctrlvec_rejected", threw, label);
    };

    auto expect_lora_throws = [&](const char* label, const fs::path& p, float strength) {
        bool threw = false;
        try {
            const std::array<lora::File, 1> files = {lora::File{p, strength, lora::Apply::fold}};
            (void)lora::open(files, linears);
        } catch (const std::exception&) {
            threw = true;
        }
        rep.check("corrupt_lora_rejected", threw, label);
    };

    const fs::path empty_f = td.path / "empty.gguf";
    {
        std::ofstream o(empty_f, std::ios::binary);
    }
    const fs::path trunc_f = td.path / "trunc.gguf";
    {
        std::ofstream o(trunc_f, std::ios::binary);
        o << "GGUF\x03\x00\x00\x00";
    }
    const fs::path missing_f = td.path / "does_not_exist.gguf";

    for (const auto& [tag, p] : std::array<std::pair<const char*, fs::path>, 3>{
             {{"empty", empty_f}, {"trunc", trunc_f}, {"missing", missing_f}}}) {
        edit::Settings s{};
        s.control_vectors.push_back({p, 1.0f});
        expect_edit_throws(tag, s);
        expect_lora_throws(tag, p, 1.0f);
    }

    const fs::path bad_dim = td.path / "bad_dim.gguf";
    write_cvec_gguf(bad_dim, {make_f32_tensor("direction.1", std::vector<float>(128, 1.0f))});
    {
        edit::Settings s{};
        s.control_vectors.push_back({bad_dim, 1.0f});
        expect_edit_throws("mismatched_hidden_128_vs_64", s);
    }

    const fs::path oob_layer = td.path / "oob_layer.gguf";
    write_cvec_gguf(oob_layer, {make_f32_tensor("direction.999", std::vector<float>(64, 1.0f))});
    {
        edit::Settings s{};
        s.control_vectors.push_back({oob_layer, 1.0f});
        expect_edit_throws("out_of_range_layer_999", s);
    }

    const fs::path nan_vec = td.path / "nan_vec.gguf";
    {
        std::vector<float> v(64, 0.1f);
        v[7] = std::numeric_limits<float>::quiet_NaN();
        write_cvec_gguf(nan_vec, {make_f32_tensor("direction.1", v)});
        edit::Settings s{};
        s.control_vectors.push_back({nan_vec, 1.0f});
        expect_edit_throws("nan_ctrlvec_tensor", s);
    }

    const fs::path good_vec = td.path / "good_vec.gguf";
    write_cvec_gguf(good_vec, {make_f32_tensor("direction.1", std::vector<float>(64, 0.2f))});
    for (float bad_scale :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity()}) {
        edit::Settings s{};
        s.control_vectors.push_back({good_vec, bad_scale});
        expect_edit_throws("nonfinite_ctrlvec_scale", s);
    }

    {
        edit::Settings s{};
        s.control_vectors.push_back({good_vec, 1.0f});
        s.control_layer_start = 3;
        s.control_layer_end = 1;
        expect_edit_throws("inverted_control_layer_range", s);
    }

    {
        const fs::path bad_rank_lora = td.path / "bad_rank_lora.gguf";
        std::vector<float> a_w(64 * 4, 0.1f);
        std::vector<float> b_w(64 * 2, 0.2f);
        std::vector<std::byte> a_raw(a_w.size() * sizeof(float));
        std::vector<std::byte> b_raw(b_w.size() * sizeof(float));
        std::memcpy(a_raw.data(), a_w.data(), a_raw.size());
        std::memcpy(b_raw.data(), b_w.data(), b_raw.size());
        write_gguf_lora(bad_rank_lora, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 4}, a_raw},
                         {"blk.0.attn_q.weight.lora_b", 0, {2, 64}, b_raw}});
        expect_lora_throws("mismatched_lora_rank_4_vs_2", bad_rank_lora, 1.0f);
    }

    {
        const fs::path zero_rank_lora = td.path / "zero_rank_lora.gguf";
        write_gguf_lora(zero_rank_lora, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 0}, {}},
                         {"blk.0.attn_q.weight.lora_b", 0, {0, 64}, {}}});
        expect_lora_throws("zero_rank_lora", zero_rank_lora, 1.0f);
    }

    {
        const fs::path nan_lora = td.path / "nan_lora.gguf";
        std::vector<float> a_w(64 * 4, 0.1f);
        std::vector<float> b_w(64 * 4, 0.2f);
        a_w[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<std::byte> a_raw(a_w.size() * sizeof(float));
        std::vector<std::byte> b_raw(b_w.size() * sizeof(float));
        std::memcpy(a_raw.data(), a_w.data(), a_raw.size());
        std::memcpy(b_raw.data(), b_w.data(), b_raw.size());
        write_gguf_lora(nan_lora, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 4}, a_raw},
                         {"blk.0.attn_q.weight.lora_b", 0, {4, 64}, b_raw}});
        expect_lora_throws("nan_lora_weights", nan_lora, 1.0f);
        expect_lora_throws("nan_lora_strength", nan_lora, std::numeric_limits<float>::quiet_NaN());
    }

    {
        const fs::path neg_layer = td.path / "neg_layer.gguf";
        write_cvec_gguf(neg_layer, {make_f32_tensor("direction.-1", std::vector<float>(64, 1.0f))});
        edit::Settings s{};
        s.control_vectors.push_back({neg_layer, 1.0f});
        expect_edit_throws("negative_layer_direction_-1", s);
    }

    {
        edit::Settings s_cancel{};
        s_cancel.control_vectors = {{good_vec, 1.75f}, {good_vec, -1.75f}};
        const edit::ParsedPlan pc = edit::parse(s_cancel, cfg);
        rep.check("edit_cancelling_scales_is_none",
                  pc.kind == edit::Kind::none && pc.hash == 0 && pc.blob.empty());
    }

    {
        const fs::path huge_vec = td.path / "huge_vec.gguf";
        write_cvec_gguf(huge_vec, {make_f32_tensor("direction.1", std::vector<float>(64, 1e38f))});
        edit::Settings s_ovf{};
        s_ovf.control_vectors = {{huge_vec, 2.0f}, {huge_vec, 2.0f}};
        expect_edit_throws("overflow_sum_1e38_plus_1e38", s_ovf);
    }

    {
        const std::size_t v = static_cast<std::size_t>(cfg.effective_visits());
        const std::size_t h = static_cast<std::size_t>(cfg.hidden);
        std::vector<float> zero_dirs(v * h, 0.0f);
        std::vector<float> ones_w(v, 0.5f);
        const fs::path zero_ablate = td.path / "zero_ablate.safetensors";
        const std::vector<safetensors::WriteTensor> zt = {
            {"attn_dirs", weights::Storage::f32, {static_cast<int64_t>(v), static_cast<int64_t>(h)},
             std::as_bytes(std::span<const float>(zero_dirs))},
            {"mlp_dirs", weights::Storage::f32, {static_cast<int64_t>(v), static_cast<int64_t>(h)},
             std::as_bytes(std::span<const float>(zero_dirs))},
            {"attn_w", weights::Storage::f32, {static_cast<int64_t>(v)},
             std::as_bytes(std::span<const float>(ones_w))},
            {"mlp_w", weights::Storage::f32, {static_cast<int64_t>(v)},
             std::as_bytes(std::span<const float>(ones_w))},
        };
        safetensors::write_file(zero_ablate, zt);
        edit::Settings s_za{};
        s_za.ablation_path = zero_ablate;
        const edit::ParsedPlan pza = edit::parse(s_za, cfg);
        bool all_finite = true;
        if (!pza.blob.empty()) {
            const std::size_t n_f = pza.blob.size() / sizeof(float);
            const auto* fp = reinterpret_cast<const float*>(pza.blob.data());
            for (std::size_t i = 0; i < n_f; ++i) {
                if (!std::isfinite(fp[i])) {
                    all_finite = false;
                    break;
                }
            }
        }
        rep.check("zero_norm_ablate_dir_finite", all_finite);

        {
            std::vector<float> bad_dirs(v * h, 0.1f);
            bad_dirs[3] = std::numeric_limits<float>::quiet_NaN();
            const fs::path st_bad = td.path / "st_bad_attn_dirs.safetensors";
            safetensors::write_file(
                st_bad,
                std::vector<safetensors::WriteTensor>{
                    {"attn_dirs", weights::Storage::f32,
                     {static_cast<int64_t>(v), static_cast<int64_t>(h)},
                     std::as_bytes(std::span<const float>(bad_dirs))},
                    {"mlp_dirs", weights::Storage::f32,
                     {static_cast<int64_t>(v), static_cast<int64_t>(h)},
                     std::as_bytes(std::span<const float>(zero_dirs))},
                    {"attn_w", weights::Storage::f32, {static_cast<int64_t>(v)},
                     std::as_bytes(std::span<const float>(ones_w))},
                    {"mlp_w", weights::Storage::f32, {static_cast<int64_t>(v)},
                     std::as_bytes(std::span<const float>(ones_w))},
                });
            edit::Settings sb{};
            sb.ablation_path = st_bad;
            expect_edit_throws("safetensors_nan_attn_dirs", sb);
        }
        {
            std::vector<float> bad_vecs(v * h, 0.1f);
            bad_vecs[5] = std::numeric_limits<float>::infinity();
            const fs::path st_bad = td.path / "st_bad_steer_vecs.safetensors";
            safetensors::write_file(
                st_bad,
                std::vector<safetensors::WriteTensor>{
                    {"attn_vecs", weights::Storage::f32,
                     {static_cast<int64_t>(v), static_cast<int64_t>(h)},
                     std::as_bytes(std::span<const float>(bad_vecs))},
                    {"attn_alpha", weights::Storage::f32, {static_cast<int64_t>(v)},
                     std::as_bytes(std::span<const float>(ones_w))},
                    {"mlp_vecs", weights::Storage::f32,
                     {static_cast<int64_t>(v), static_cast<int64_t>(h)},
                     std::as_bytes(std::span<const float>(bad_vecs))},
                    {"mlp_alpha", weights::Storage::f32, {static_cast<int64_t>(v)},
                     std::as_bytes(std::span<const float>(ones_w))},
                });
            edit::Settings sb{};
            sb.steer_path = st_bad;
            sb.steer_scale = 1.0f;
            expect_edit_throws("safetensors_inf_steer_vecs", sb);
        }
    }

    {
        const std::vector<float> a_ok(4 * 64, 0.1f);
        const std::vector<float> b_ok(64 * 4, 0.1f);
        const std::vector<float> inf_v(4 * 64, std::numeric_limits<float>::infinity());
        const std::vector<float> nan_scale(64, std::numeric_limits<float>::quiet_NaN());
        const float nan_alpha = std::numeric_limits<float>::quiet_NaN();

        const fs::path dora_nan = td.path / "dora_nan.safetensors";
        safetensors::write_file(
            dora_nan,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.attn_q.weight.lora_A.weight", weights::Storage::f32, {4, 64},
                 std::as_bytes(std::span<const float>(a_ok))},
                {"blk.0.attn_q.weight.lora_B.weight", weights::Storage::f32, {64, 4},
                 std::as_bytes(std::span<const float>(b_ok))},
                {"blk.0.attn_q.weight.lora_magnitude_vector", weights::Storage::f32, {64},
                 std::as_bytes(std::span<const float>(nan_scale))},
            });
        expect_lora_throws("dora_nan_magnitude_vector", dora_nan, 1.0f);

        const fs::path inf_st = td.path / "inf_lora.safetensors";
        safetensors::write_file(
            inf_st,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.attn_q.weight.lora_A.weight", weights::Storage::f32, {4, 64},
                 std::as_bytes(std::span<const float>(inf_v))},
                {"blk.0.attn_q.weight.lora_B.weight", weights::Storage::f32, {64, 4},
                 std::as_bytes(std::span<const float>(b_ok))},
            });
        expect_lora_throws("inf_safetensors_lora_a", inf_st, 1.0f);

        const fs::path orphan_alpha = td.path / "orphan_alpha.safetensors";
        safetensors::write_file(
            orphan_alpha,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.attn_q.weight.alpha", weights::Storage::f32, {1},
                 std::as_bytes(std::span<const float>(&nan_alpha, 1))},
            });
        expect_lora_throws("orphan_nan_alpha", orphan_alpha, 1.0f);

        const fs::path conflict_kinds = td.path / "conflict_kinds.safetensors";
        const std::vector<float> k_w1(8 * 8, 0.1f);
        safetensors::write_file(
            conflict_kinds,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.attn_q.weight.lora_A.weight", weights::Storage::f32, {4, 64},
                 std::as_bytes(std::span<const float>(a_ok))},
                {"blk.0.attn_q.weight.lora_B.weight", weights::Storage::f32, {64, 4},
                 std::as_bytes(std::span<const float>(b_ok))},
                {"blk.0.attn_q.weight.lokr_w1", weights::Storage::f32, {8, 8},
                 std::as_bytes(std::span<const float>(k_w1))},
                {"blk.0.attn_q.weight.lokr_w2", weights::Storage::f32, {8, 8},
                 std::as_bytes(std::span<const float>(k_w1))},
            });
        expect_lora_throws("conflicting_lora_and_lokr_kinds", conflict_kinds, 1.0f);

        const fs::path bad_loha = td.path / "bad_loha.safetensors";
        safetensors::write_file(
            bad_loha,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.attn_q.weight.hada_w1_a", weights::Storage::f32, {64, 4},
                 std::as_bytes(std::span<const float>(b_ok))},
                {"blk.0.attn_q.weight.hada_w1_b", weights::Storage::f32, {4, 64},
                 std::as_bytes(std::span<const float>(a_ok))},
            });
        expect_lora_throws("incomplete_loha_missing_w2", bad_loha, 1.0f);

        const fs::path bad_moe_3d = td.path / "bad_moe_3d.safetensors";
        const std::vector<float> m3a(3 * 4 * 64, 0.1f);
        const std::vector<float> m3b(3 * 64 * 4, 0.1f);
        safetensors::write_file(
            bad_moe_3d,
            std::vector<safetensors::WriteTensor>{
                {"blk.0.ffn_gate_exps.weight.lora_A.weight", weights::Storage::f32, {3, 4, 64},
                 std::as_bytes(std::span<const float>(m3a))},
                {"blk.0.ffn_gate_exps.weight.lora_B.weight", weights::Storage::f32, {3, 64, 4},
                 std::as_bytes(std::span<const float>(m3b))},
            });
        const std::array<lora::Linear, 1> moe_lin = {
            lora::Linear{"blk.0.ffn_gate_exps.weight", 64, 64, 64, false, 8}};
        bool moe_threw = false;
        try {
            const std::array<lora::File, 1> mf = {
                lora::File{bad_moe_3d, 1.0f, lora::Apply::fold}};
            (void)lora::open(mf, moe_lin);
        } catch (const std::exception&) {
            moe_threw = true;
        }
        rep.check("corrupt_lora_rejected", moe_threw, "wrong_3d_moe_expert_dim_3_vs_8");
    }
}

void test_concurrent_multi_adapter_and_steering_isolation_tsan(AuditReport& rep) {
    TempDir td("tsan_iso");
    const ModelConfig cfg = make_small_cfg(64, 4);

    const fs::path cvec_path = td.path / "cvec.gguf";
    write_cvec_gguf(cvec_path, {make_f32_tensor("direction.1", std::vector<float>(64, 0.5f)),
                                make_f32_tensor("direction.2", std::vector<float>(64, -0.5f))});

    const fs::path lora_path = td.path / "lora.gguf";
    {
        std::vector<float> a_w(64 * 4, 0.1f);
        std::vector<float> b_w(64 * 4, 0.2f);
        std::vector<std::byte> a_raw(a_w.size() * sizeof(float));
        std::vector<std::byte> b_raw(b_w.size() * sizeof(float));
        std::memcpy(a_raw.data(), a_w.data(), a_raw.size());
        std::memcpy(b_raw.data(), b_w.data(), b_raw.size());
        write_gguf_lora(lora_path, 8.0f,
                        {{"blk.0.attn_q.weight.lora_a", 0, {64, 4}, a_raw},
                         {"blk.0.attn_q.weight.lora_b", 0, {4, 64}, b_raw}});
    }

    const std::array<float, 3> scales = {1.5f, -1.5f, 0.0f};
    std::array<uint64_t, 3> ref_hashes{};
    for (std::size_t i = 0; i < 3; ++i) {
        edit::Settings s{};
        s.control_vectors.push_back({cvec_path, scales[i]});
        ref_hashes[i] = edit::parse(s, cfg).hash;
    }

    test::ContractConfig fcfg;
    fcfg.model_id = "lora-iso-m1";
    fcfg.max_ctx_tokens = 4096;
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    fcfg.default_tokens = fmt.tokenizer().encode("adapter ok", false);
    fcfg.default_tokens.push_back(fmt.stop_ids().front());

    serve::ServerOptions opts;
    opts.model_id = "lora-iso-m1";
    opts.max_queue = 32;
    opts.admin_api_key = "adm-lora-key";
    opts.lora_dir = td.path;
    test::TestServer ts(std::move(fcfg), fmt, opts);
    const int port = ts.server.port();

    (void)ts.cli.Get("/health");
    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> mismatches{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    const std::array<lora::Linear, 1> linears = {
        lora::Linear{"blk.0.attn_q.weight", 64, 64, 64, false, 0}};

    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                httplib::Client cli("127.0.0.1", port);
                cli.set_read_timeout(5, 0);
                gate.arrive_and_wait();
                for (int i = 0; i < 12; ++i) {
                    const std::size_t si = static_cast<std::size_t>((t + i) % 3);
                    edit::Settings es{};
                    es.control_vectors.push_back({cvec_path, scales[si]});
                    const edit::ParsedPlan ep = edit::parse(es, cfg);
                    if (ep.hash != ref_hashes[si]) {
                        mismatches.fetch_add(1, std::memory_order_relaxed);
                    }

                    const std::array<lora::File, 1> lf = {
                        lora::File{lora_path, 0.5f + 0.5f * static_cast<float>(si),
                                   lora::Apply::fold}};
                    const lora::Stack st = lora::open(lf, linears);
                    if (!lora::has_entries(st, lora::Apply::fold, "blk.0.attn_q.weight")) {
                        mismatches.fetch_add(1, std::memory_order_relaxed);
                    }

                    if ((t % 2) == 0) {
                        const Json req = test::chat_req("lora-iso-m1",
                                                        "turn " + std::to_string(t * 100 + i));
                        const auto res = cli.Post("/v1/chat/completions", {{"Expect", ""}},
                                                  req.dump(), "application/json");
                        if (!res || res->status != 200) {
                            mismatches.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        const Json bad_lora = {{"path", "../escape.gguf"}, {"strength", 1.0}};
                        const auto res = cli.Post(
                            "/admin/lora/load",
                            {{"Authorization", "Bearer adm-lora-key"}, {"Expect", ""}},
                            bad_lora.dump(), "application/json");
                        if (!res || res->status < 400 || res->status >= 500) {
                            mismatches.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } catch (...) {
                mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    rep.check("concurrent_8thread_adapter_steering_isolation",
              mismatches.load(std::memory_order_acquire) == 0,
              "mismatches=" + std::to_string(mismatches.load()));
}

}  // namespace

int main() {
    return seppia::test::run("edit_lora_steering_invariants", [] {
        AuditReport rep;
        test_zero_scale_identity_and_kv_cache_isolation(rep);
        test_corrupt_lora_and_ctrlvec_adversarial_torture(rep);
        test_concurrent_multi_adapter_and_steering_isolation_tsan(rep);
        rep.print();
        SEPPIA_TEST_EQ(rep.failures, 0);
    });
}
