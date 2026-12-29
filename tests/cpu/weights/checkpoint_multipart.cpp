#include "weights/io/checkpoint.h"
#include "core/os.h"
#include "weights/io/pack_v3.h"
#include "core/parse.h"
#include "core/perf.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "weights/qcache.h"
#include "models/common/registry.h"
#include "pack_v3_writer.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

std::vector<std::byte> bytes_of(std::string_view s) {
    std::vector<std::byte> out(s.size());
    if (!s.empty()) std::memcpy(out.data(), s.data(), s.size());
    return out;
}

void write_st_f32(const fs::path& p, const std::string& name, const std::vector<float>& vals) {
    const weights::safetensors::WriteTensor wt{
        .name = name,
        .storage = weights::Storage::f32,
        .shape = {static_cast<int64_t>(vals.size())},
        .data = std::as_bytes(std::span<const float>(vals)),
    };
    weights::safetensors::write_file(p, std::span<const weights::safetensors::WriteTensor>(&wt, 1));
}

text::ChatDialect make_test_dialect() {
    text::ChatDialect d{};
    d.name = "test_dialect";
    d.probe_token = "<|im_end|>";
    d.required_stops = {"<|im_end|>"};
    return d;
}

std::vector<std::byte> build_gguf_shard_bytes(
    const std::string& tensor_name, const std::vector<float>& vals, bool include_meta,
    std::optional<uint64_t> split_no = std::nullopt,
    std::optional<uint64_t> split_count = std::nullopt,
    std::optional<uint64_t> split_tensors = std::nullopt) {
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        tokens.push_back(text::unicode::codepoint_to_utf8(visible ? b : next_cp++));
        token_types.push_back(1);
    }
    tokens.push_back("<|im_start|>");
    token_types.push_back(3);
    tokens.push_back("<|im_end|>");
    token_types.push_back(3);

    uint64_t kv_count = 0;
    if (include_meta) kv_count += 10;
    if (split_no.has_value()) ++kv_count;
    if (split_count.has_value()) ++kv_count;
    if (split_tensors.has_value()) ++kv_count;

    test::GgufWriter w;
    w.header(1, kv_count);
    if (include_meta) {
        w.kv_str("general.architecture", "qwen3");
        w.kv_u32("qwen3.context_length", 4096);
        w.kv_str("tokenizer.ggml.model", "gpt2");
        w.kv_str("tokenizer.ggml.pre", "o200k");
        w.kv_u32("tokenizer.ggml.bos_token_id", 256);
        w.kv_u32("tokenizer.ggml.eos_token_id", 257);
        w.kv_str_array("tokenizer.ggml.tokens", tokens);
        w.kv_i32_array("tokenizer.ggml.token_type", token_types);
        w.kv_str_array("tokenizer.ggml.merges", merges);
        w.kv_str("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");
    }
    if (split_no.has_value()) {
        w.kv_header("split.no", weights::gguf::ValueType::uint64);
        w.pod<uint64_t>(*split_no);
    }
    if (split_count.has_value()) {
        w.kv_header("split.count", weights::gguf::ValueType::uint64);
        w.pod<uint64_t>(*split_count);
    }
    if (split_tensors.has_value()) {
        w.kv_header("split.tensors.count", weights::gguf::ValueType::uint64);
        w.pod<uint64_t>(*split_tensors);
    }
    w.add_f32_tensor(tensor_name, {static_cast<uint64_t>(vals.size())}, vals);
    w.emit_tensors(32);
    return w.buf;
}

void write_bytes(const fs::path& p, const std::vector<std::byte>& data) {
    test::detail::write_bytes_file(p, data);
}

void test_split_gguf_and_hf_symlinks() {
    test::TempDir tmp("seppia_split_gguf");
    const fs::path s1 = tmp.child("demo-00001-of-00003.gguf");
    const fs::path s2 = tmp.child("demo-00002-of-00003.gguf");
    const fs::path s3 = tmp.child("demo-00003-of-00003.gguf");

    write_bytes(s1, build_gguf_shard_bytes("t1", {1.0f, 2.0f}, true, 0, 3, 3));
    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 1, 3, std::nullopt));
    write_bytes(s3, build_gguf_shard_bytes("t3", {5.0f, 6.0f}, false, 2, 3, std::nullopt));

    SEPPIA_TEST_CHECK(weights::checkpoint::is_checkpoint_file(s2));
    SEPPIA_TEST_EQ(weights::checkpoint::resolve_model_path(s2), s1);
    SEPPIA_TEST_EQ(weights::checkpoint::resolve_model_path(s3), s1);

    {
        const weights::checkpoint::Bundle b1(s1);
        const weights::checkpoint::Bundle b2(s2);
        const weights::checkpoint::Bundle b3(s3);
        SEPPIA_TEST_EQ(b1.size(), std::size_t{3});
        SEPPIA_TEST_EQ(b2.size(), std::size_t{3});
        SEPPIA_TEST_EQ(b3.size(), std::size_t{3});
        SEPPIA_TEST_EQ(b2.container(), weights::Container::gguf);
        SEPPIA_TEST_NEAR(b2.read_f32("t3")[1], 6.0f, 1e-6);
    }

    const models::DetectedModel det = models::detect_model(s2);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::qwen3);
    const text::Tokenizer tok = text::Tokenizer::load(s2);
    SEPPIA_TEST_EQ(tok.vocab_size(), std::size_t{258});
    const text::ChatFormat fmt = text::ChatFormat::load(s2, make_test_dialect());
    SEPPIA_TEST_EQ(fmt.tokenizer().vocab_size(), std::size_t{258});

    const uint64_t fp1 = weights::qcache::fingerprint(s1);
    const uint64_t fp2 = weights::qcache::fingerprint(s2);
    SEPPIA_TEST_EQ(fp1, fp2);

    const fs::path blobs = tmp.child("blobs");
    const fs::path snap = tmp.path() / "snapshots" / "rev1";
    fs::create_directories(blobs);
    fs::create_directories(snap);
    write_bytes(blobs / "b1", build_gguf_shard_bytes("t1", {1.0f, 2.0f}, true, 0, 3, 3));
    write_bytes(blobs / "b2", build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 1, 3, std::nullopt));
    write_bytes(blobs / "b3", build_gguf_shard_bytes("t3", {5.0f, 6.0f}, false, 2, 3, std::nullopt));

    const fs::path l1 = snap / "hf-00001-of-00003.gguf";
    const fs::path l2 = snap / "hf-00002-of-00003.gguf";
    const fs::path l3 = snap / "hf-00003-of-00003.gguf";
#ifndef _WIN32
    fs::create_symlink(fs::path("..") / ".." / "blobs" / "b1", l1);
    fs::create_symlink(fs::path("..") / ".." / "blobs" / "b2", l2);
    fs::create_symlink(fs::path("..") / ".." / "blobs" / "b3", l3);
    const weights::checkpoint::Bundle b_sym(l2);
    SEPPIA_TEST_EQ(b_sym.size(), std::size_t{3});
    SEPPIA_TEST_NEAR(b_sym.read_f32("t1")[0], 1.0f, 1e-6);
    SEPPIA_TEST_NEAR(b_sym.read_f32("t3")[1], 6.0f, 1e-6);
#else
    std::error_code ec;
    fs::create_symlink(fs::path("..") / ".." / "blobs" / "b1", l1, ec);
    if (!ec) {
        fs::create_symlink(fs::path("..") / ".." / "blobs" / "b2", l2);
        fs::create_symlink(fs::path("..") / ".." / "blobs" / "b3", l3);
        const weights::checkpoint::Bundle b_sym(l2);
        SEPPIA_TEST_EQ(b_sym.size(), std::size_t{3});
    } else {
        fs::copy_file(blobs / "b1", l1);
        fs::copy_file(blobs / "b2", l2);
        fs::copy_file(blobs / "b3", l3);
        const weights::checkpoint::Bundle b_rel(snap / "." / "hf-00002-of-00003.gguf");
        SEPPIA_TEST_EQ(b_rel.size(), std::size_t{3});
    }
#endif

    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f, 9.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                                           false, 1, 3, std::nullopt));
    SEPPIA_TEST_CHECK(weights::qcache::fingerprint(s1) != fp1);

    fs::remove(s2);
    bool missing_threw = false;
    try {
        (void)weights::checkpoint::Bundle(s1);
    } catch (const std::runtime_error& e) {
        missing_threw = std::string(e.what()).find("demo-00002-of-00003.gguf") != std::string::npos;
    }
    SEPPIA_TEST_CHECK(missing_threw);

    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 1, 4, std::nullopt));
    SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1), std::runtime_error);

    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 5, 3, std::nullopt));
    SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1), std::runtime_error);

    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 1,
                                           static_cast<uint64_t>(UINT32_MAX) + 1ULL, std::nullopt));
    SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1), std::runtime_error);

    write_bytes(s2, build_gguf_shard_bytes("t2", {3.0f, 4.0f}, false, 1, 3, std::nullopt));
    write_bytes(s1, build_gguf_shard_bytes("t1", {1.0f, 2.0f}, true, 0, 3, 99));
    SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1), std::runtime_error);
}

void test_split_gguf_metadata_and_override() {
    test::TempDir tmp("seppia_split_gguf_meta");

    {
        const fs::path d = tmp.child("true_split_missing");
        fs::create_directories(d);
        const fs::path s1 = d / "model-00001-of-00002.gguf";
        write_bytes(s1, build_gguf_shard_bytes("t1", {1.0f, 2.0f}, true, 0, 2, 2));
        SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1), std::runtime_error);
    }

    {
        const fs::path d = tmp.child("single_no_split_meta");
        fs::create_directories(d);
        const fs::path s1 = d / "single-00001-of-00002.gguf";
        write_bytes(s1, build_gguf_shard_bytes("t1", {1.5f, 2.5f}, true));
        const weights::checkpoint::Bundle b(s1);
        SEPPIA_TEST_EQ(b.size(), std::size_t{1});
        SEPPIA_TEST_NEAR(b.read_f32("t1")[1], 2.5f, 1e-6);
        SEPPIA_TEST_CHECK(weights::qcache::fingerprint(s1) != 0ULL);
    }

    {
        const fs::path d = tmp.child("single_split_count_1");
        fs::create_directories(d);
        const fs::path s1 = d / "single1-00001-of-00002.gguf";
        write_bytes(s1, build_gguf_shard_bytes("t1", {3.5f, 4.5f}, true, 0, 1, 1));
        const weights::checkpoint::Bundle b(s1);
        SEPPIA_TEST_EQ(b.size(), std::size_t{1});
        SEPPIA_TEST_NEAR(b.read_f32("t1")[0], 3.5f, 1e-6);
    }

    {
        const fs::path d = tmp.child("single_named_shard2");
        fs::create_directories(d);
        const fs::path s2 = d / "standalone-00002-of-00002.gguf";
        write_bytes(s2, build_gguf_shard_bytes("t_only", {7.0f, 8.0f}, true));
        SEPPIA_TEST_EQ(weights::checkpoint::resolve_model_path(s2), s2);
        const weights::checkpoint::Bundle b(s2);
        SEPPIA_TEST_EQ(b.size(), std::size_t{1});
        SEPPIA_TEST_NEAR(b.read_f32("t_only")[1], 8.0f, 1e-6);
    }

    {
        const fs::path d = tmp.child("split_with_ple_override");
        fs::create_directories(d);
        const fs::path s1 = d / "qwen4-00001-of-00002.gguf";
        const fs::path ple = d / "ple-q5_1.gguf";
        write_bytes(s1, build_gguf_shard_bytes("blk.0.attn_q.weight", {1.0f, 2.0f}, true, 0, 2, 2));
        write_bytes(ple, build_gguf_shard_bytes("per_layer_token_embd.weight", {9.0f, 10.0f}, false));
        const std::array<fs::path, 1> extras = {ple};
        SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1, extras, {.allow_override = false}),
                           std::runtime_error);
        const weights::checkpoint::Bundle b(s1, extras, {.allow_override = true});
        SEPPIA_TEST_EQ(b.size(), std::size_t{2});
        SEPPIA_TEST_NEAR(b.read_f32("blk.0.attn_q.weight")[0], 1.0f, 1e-6);
        SEPPIA_TEST_NEAR(b.read_f32("per_layer_token_embd.weight")[1], 10.0f, 1e-6);
    }

    {
        const fs::path d = tmp.child("three_shard_partial_override");
        fs::create_directories(d);
        const fs::path s1 = d / "tri-00001-of-00003.gguf";
        const fs::path s2 = d / "tri-00002-of-00003.gguf";
        const fs::path s3 = d / "tri-00003-of-00003.gguf";
        const fs::path ple = d / "ple.gguf";
        write_bytes(s1, build_gguf_shard_bytes("t1", {1.0f}, true, 0, 3, 3));
        write_bytes(s2, build_gguf_shard_bytes("t2", {2.0f}, false, 1, 3, std::nullopt));
        write_bytes(ple, build_gguf_shard_bytes("t_ple", {3.0f}, false));
        const std::array<fs::path, 1> extras = {ple};

        {
            const weights::checkpoint::Bundle b(s1, extras, {.allow_override = true});
            SEPPIA_TEST_EQ(b.size(), std::size_t{3});
            SEPPIA_TEST_NEAR(b.read_f32("t2")[0], 2.0f, 1e-6);
            SEPPIA_TEST_NEAR(b.read_f32("t_ple")[0], 3.0f, 1e-6);
        }

        write_bytes(s2, build_gguf_shard_bytes("t2", {2.0f}, false, 1, 4, std::nullopt));
        SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1, extras, {.allow_override = true}),
                           std::runtime_error);

        fs::remove(s2);
        write_bytes(s3, build_gguf_shard_bytes("t3", {4.0f}, false, 2, 3, std::nullopt));
        SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(s1, extras, {.allow_override = true}),
                           std::runtime_error);
    }
}

void test_safetensors_discovery_and_security() {
    test::TempDir tmp("seppia_st_discover");

    {
        const fs::path d = tmp.child("p2_custom_index");
        fs::create_directories(d);
        write_st_f32(d / "part_a.safetensors", "w.a", {1.0f, 2.0f});
        write_st_f32(d / "part_b.safetensors", "w.b", {3.0f, 4.0f});
        test::write_text_file(
            d / "custom.safetensors.index.json",
            R"({"weight_map":{"w.a":"part_a.safetensors","w.b":"part_b.safetensors"}})");
        {
            const weights::safetensors::Bundle b(d);
            SEPPIA_TEST_EQ(b.size(), std::size_t{2});
            SEPPIA_TEST_NEAR(b.read_f32("w.b")[0], 3.0f, 1e-6);
        }

        test::write_text_file(
            d / "second.safetensors.index.json",
            R"({"weight_map":{"w.a":"part_a.safetensors"}})");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d), std::runtime_error);
    }

    {
        const fs::path d = tmp.child("p4_numbered");
        fs::create_directories(d);
        write_st_f32(d / "weights-00001-of-00002.safetensors", "a", {1.0f});
        write_st_f32(d / "weights-00002-of-00002.safetensors", "b", {2.0f});
        {
            const weights::safetensors::Bundle b_dir(d);
            SEPPIA_TEST_EQ(b_dir.size(), std::size_t{2});
            const weights::safetensors::Bundle b_file(d / "weights-00002-of-00002.safetensors");
            SEPPIA_TEST_EQ(b_file.size(), std::size_t{2});
        }

        write_st_f32(d / "weights-00002-of-00002.safetensors", "a", {9.0f});
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d), std::runtime_error);

        fs::remove(d / "weights-00002-of-00002.safetensors");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d), std::runtime_error);

        write_st_f32(d / "weights-00002-of-00003.safetensors", "b", {2.0f});
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d), std::runtime_error);

        SEPPIA_TEST_CHECK(!parse::numbered_shard("weights-00000-of-00002.safetensors", ".safetensors").has_value());
        SEPPIA_TEST_CHECK(!parse::numbered_shard("weights-00003-of-00002.safetensors", ".safetensors").has_value());
    }

    {
        const fs::path d = tmp.child("p5_consolidated");
        fs::create_directories(d);
        write_st_f32(d / "consolidated.00.safetensors", "c0", {1.0f});
        write_st_f32(d / "consolidated.01.safetensors", "c1", {2.0f});
        write_st_f32(d / "consolidated.02.safetensors", "c2", {3.0f});
        {
            const weights::safetensors::Bundle b(d);
            SEPPIA_TEST_EQ(b.size(), std::size_t{3});
        }

        fs::remove(d / "consolidated.01.safetensors");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d), std::runtime_error);
    }

    {
        const fs::path d = tmp.child("weight_map_jail");
        fs::create_directories(d);
        write_st_f32(tmp.child("escape.safetensors"), "bad", {1.0f});
        test::write_text_file(d / "esc.json",
                              R"({"weight_map":{"bad":"../escape.safetensors"}})");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d / "esc.json"), std::runtime_error);

        test::write_text_file(d / "abs.json",
                              R"({"weight_map":{"bad":"/abs/path.safetensors"}})");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(d / "abs.json"), std::runtime_error);

#ifndef _WIN32
        const fs::path blobs = tmp.child("st_blobs");
        const fs::path snap = tmp.path() / "st_snap" / "r1";
        fs::create_directories(blobs);
        fs::create_directories(snap);
        write_st_f32(blobs / "blob0", "ok", {7.0f});
        fs::create_symlink(fs::path("..") / ".." / "st_blobs" / "blob0", snap / "shard0.safetensors");
        test::write_text_file(snap / "model.safetensors.index.json",
                              R"({"weight_map":{"ok":"shard0.safetensors"}})");
        const weights::safetensors::Bundle b_sym(snap);
        SEPPIA_TEST_NEAR(b_sym.read_f32("ok")[0], 7.0f, 1e-6);
#endif
    }

    {
        const fs::path d = tmp.child("standalone_st");
        fs::create_directories(d);
        const fs::path st = d / "custom_weights.safetensors";
        write_st_f32(st, "w", {1.5f});
        test::write_text_file(d / "config.json", R"({"model_type":"qwen3","vocab_size":258})");
        const std::array<std::string_view, 2> specs = {"<|im_start|>", "<|im_end|>"};
        test::write_text_file(d / "tokenizer.json", test::make_byte_tokenizer_json(specs));
        test::write_text_file(d / "chat_template.jinja",
                              "{% for m in messages %}{{ m.content }}{% endfor %}");

        SEPPIA_TEST_CHECK(weights::checkpoint::is_checkpoint_file(st));
        SEPPIA_TEST_EQ(models::detect_model(st).family, models::ArchFamily::qwen3);
        SEPPIA_TEST_EQ(text::Tokenizer::load(st).vocab_size(), std::size_t{258});
        SEPPIA_TEST_EQ(text::ChatFormat::load(st, make_test_dialect()).tokenizer().vocab_size(),
                       std::size_t{258});
    }
}

void test_replaced_checkpoint_keys() {
    test::TempDir tmp("checkpoint_keys");
    const auto model = tmp.child("base-00001-of-00002.gguf");
    const auto shard = tmp.child("base-00002-of-00002.gguf");
    const auto overlay = tmp.child("extra.safetensors");
    const auto other = tmp.child("other");
    fs::create_directory(other);
    const auto emit = [&](const fs::path& path, float value) {
        if (path.extension() == ".safetensors") {
            write_st_f32(path, "extra", {value});
        } else {
            const bool is_first = path.filename() == model.filename();
            write_bytes(path, build_gguf_shard_bytes(is_first ? "first" : "second", {value},
                                                     is_first, is_first ? 0u : 1u, 2u, 2u));
        }
    };
    for (const auto& file : {model, shard, overlay}) {
        for (const auto& path : {model, shard, overlay}) emit(path, 1.0f);
        const std::array extras{overlay};
        const auto key = [&](const fs::path& primary, const fs::path& extra) {
            return weights::qcache::key(weights::qcache::fingerprint(primary, std::array{extra}),
                               weights::QuantFormat::int8);
        };
        const auto original = key(model, overlay);
        SEPPIA_TEST_EQ(key(shard, overlay), original);
        SEPPIA_TEST_EQ(key(tmp.path() / "." / model.filename(), overlay), original);
        const std::array data{std::byte{1}};
        const std::array scales{1.0f};
        const weights::qcache::TensorBlob blob{1, 0, weights::QuantFormat::int8, 1, 1, data,
                                      std::as_bytes(std::span(scales))};
        const auto archive = weights::qcache::path(tmp.path(), original);
        SEPPIA_TEST_CHECK(weights::qcache::save(archive, original, std::span(&blob, 1)));
        SEPPIA_TEST_CHECK(weights::qcache::load(archive, original).has_value());
        const auto next = other / file.filename();
        emit(next, 2.0f);
        const auto stamp = fs::last_write_time(file);
        fs::last_write_time(next, stamp);
        SEPPIA_TEST_EQ(fs::file_size(file), fs::file_size(next));
        if (file == overlay) SEPPIA_TEST_CHECK(key(model, next) != original);
        os::atomic_replace(next, file);
        SEPPIA_TEST_EQ(fs::last_write_time(file), stamp);
        const weights::checkpoint::Bundle current(model, extras);
        const auto name = file == model ? "first" : file == shard ? "second" : "extra";
        SEPPIA_TEST_EQ(current.read_f32(name).at(0), 2.0f);
        const auto replacement = key(shard, overlay);
        SEPPIA_TEST_EQ(replacement, key(model, overlay));
        SEPPIA_TEST_CHECK(!weights::qcache::load(archive, replacement).has_value());
    }
}

void test_heterogeneous_overlays_and_pack_metadata() {
    test::TempDir tmp("seppia_hetero");
    const fs::path base_st = tmp.child("base.safetensors");
    const fs::path extra_gguf = tmp.child("extra.gguf");
    const fs::path extra_st2 = tmp.child("extra2.safetensors");
    const fs::path override_st = tmp.child("override.safetensors");

    write_st_f32(base_st, "primary.w", {1.0f, 2.0f});
    write_bytes(extra_gguf, build_gguf_shard_bytes("overlay.gg", {3.5f, 4.5f}, true));
    write_st_f32(extra_st2, "overlay.st2", {5.5f, 6.5f});
    write_st_f32(override_st, "primary.w", {9.0f, 10.0f});

    {
        const std::array<fs::path, 2> extras = {extra_gguf, extra_st2};
        const weights::checkpoint::Bundle b(base_st, extras);
        SEPPIA_TEST_EQ(b.container(), weights::Container::safetensors);
        SEPPIA_TEST_CHECK(b.gguf() == nullptr);
        SEPPIA_TEST_CHECK(b.gguf_of("primary.w") == nullptr);
        SEPPIA_TEST_CHECK(b.gguf_of("overlay.gg") != nullptr);
        SEPPIA_TEST_EQ(b.require("primary.w").source_container, weights::Container::safetensors);
        SEPPIA_TEST_EQ(b.require("overlay.gg").source_container, weights::Container::gguf);
        SEPPIA_TEST_NEAR(b.read_f32("primary.w")[1], 2.0f, 1e-6);
        SEPPIA_TEST_NEAR(b.read_f32("overlay.gg")[0], 3.5f, 1e-6);
        SEPPIA_TEST_NEAR(b.read_f32("overlay.st2")[1], 6.5f, 1e-6);
    }

    {
        const std::array<fs::path, 1> extras = {extra_st2};
        const weights::checkpoint::Bundle b(extra_gguf, extras);
        SEPPIA_TEST_EQ(b.container(), weights::Container::gguf);
        SEPPIA_TEST_CHECK(b.gguf() != nullptr);
        SEPPIA_TEST_NEAR(b.read_f32("overlay.gg")[1], 4.5f, 1e-6);
        SEPPIA_TEST_NEAR(b.read_f32("overlay.st2")[0], 5.5f, 1e-6);
    }

    {
        const std::array<fs::path, 1> extras = {override_st};
        SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(base_st, extras), std::runtime_error);
        const weights::checkpoint::Bundle b(base_st, extras, {.allow_override = true});
        SEPPIA_TEST_NEAR(b.read_f32("primary.w")[0], 9.0f, 1e-6);
    }

    {
        const fs::path dup_dir = tmp.child("dup_split");
        fs::create_directories(dup_dir);
        write_bytes(dup_dir / "d-00001-of-00002.gguf", build_gguf_shard_bytes("same", {1.0f}, true));
        write_bytes(dup_dir / "d-00002-of-00002.gguf", build_gguf_shard_bytes("same", {2.0f}, false));
        SEPPIA_TEST_THROWS(
            (void)weights::checkpoint::Bundle(dup_dir / "d-00001-of-00002.gguf",
                                     std::span<const fs::path>{}, {.allow_override = true}),
            std::runtime_error);
    }

    {
        const fs::path pack_gguf = tmp.child("model_g-01.seppia");
        test::write_pack_v3_fixture(
            pack_gguf,
            {
                {"gguf", build_gguf_shard_bytes("pack.w", {2.25f, 3.25f}, true), 0},
                {"meta.txt", bytes_of("ok"), 1},
            });
        const std::array<fs::path, 1> extras = {extra_st2};
        const weights::checkpoint::Bundle b(pack_gguf, extras);
        SEPPIA_TEST_EQ(b.container(), weights::Container::gguf);
        SEPPIA_TEST_CHECK(b.verify_all_packs());
        SEPPIA_TEST_EQ(b.pack_ids().size(), std::size_t{1});
        SEPPIA_TEST_NEAR(b.read_f32("pack.w")[0], 2.25f, 1e-6);
        SEPPIA_TEST_NEAR(b.read_f32("overlay.st2")[0], 5.5f, 1e-6);
        SEPPIA_TEST_EQ(models::detect_model(pack_gguf).family, models::ArchFamily::qwen3);
        SEPPIA_TEST_EQ(text::Tokenizer::load(pack_gguf).vocab_size(), std::size_t{258});
        SEPPIA_TEST_EQ(text::ChatFormat::load(pack_gguf, make_test_dialect()).tokenizer().vocab_size(),
                       std::size_t{258});

        const uint64_t fp_no_extra = weights::qcache::fingerprint(pack_gguf);
        const uint64_t fp_with_extra = weights::qcache::fingerprint(pack_gguf, extras);
        SEPPIA_TEST_CHECK(fp_no_extra != fp_with_extra);

        const fs::path pack_rev2 = tmp.child("model_g2-01.seppia");
        test::write_pack_v3_fixture(
            pack_rev2,
            {
                {"gguf", build_gguf_shard_bytes("pack.w", {2.25f, 9.25f}, true), 0},
                {"meta.txt", bytes_of("ok"), 1},
            });
        SEPPIA_TEST_CHECK(weights::qcache::fingerprint(pack_gguf) != weights::qcache::fingerprint(pack_rev2));
    }

    {
        const std::array<std::string_view, 2> specs = {"<|im_start|>", "<|im_end|>"};
        const fs::path pack_nongguf = tmp.child("nongguf.basalt");
        test::write_pack_v3_fixture(
            pack_nongguf,
            {
                {"config.json", bytes_of(R"({"model_type":"qwen3","vocab_size":258})"), 0},
                {"tokenizer/tokenizer.json", bytes_of(test::make_byte_tokenizer_json(specs)), 0},
                {"chat_template.jinja",
                 bytes_of("{% for m in messages %}{{ m.content }}{% endfor %}"), 0},
            },
            {.magic = weights::pack::Magic::basalt_mf});
        SEPPIA_TEST_EQ(models::detect_model(pack_nongguf).family, models::ArchFamily::qwen3);
        SEPPIA_TEST_EQ(text::Tokenizer::load(pack_nongguf).vocab_size(), std::size_t{258});
        SEPPIA_TEST_EQ(
            text::ChatFormat::load(pack_nongguf, make_test_dialect()).tokenizer().vocab_size(),
            std::size_t{258});
    }

    {
        const fs::path ambig = tmp.child("ambig_dir");
        fs::create_directories(ambig);
        write_bytes(ambig / "m.gguf", build_gguf_shard_bytes("w", {1.0f}, true));
        test::write_pack_v3_fixture(ambig / "m.seppia", {{"config.json", bytes_of("{}"), 0}});
        SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path(ambig), std::runtime_error);
    }
}

void test_fd_vma_headroom_matrix() {
    os::FdLimitInfo tight{};
    tight.soft_limit = 200;
    tight.open_fds = 100;
    tight.max_map_count = 65536;
    tight.current_map_count = 100;

    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(32, tight).status, os::HeadroomStatus::ok);
    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(33, tight).status, os::HeadroomStatus::insufficient);

    os::FdLimitInfo low = tight;
    low.soft_limit = 300;
    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(33, low).status, os::HeadroomStatus::low_warning);

    os::FdLimitInfo plenty = tight;
    plenty.soft_limit = 1000;
    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(33, plenty).status, os::HeadroomStatus::ok);

    os::FdLimitInfo unlim{};
    unlim.soft_limit = 0;
    unlim.open_fds = 500;
    unlim.max_map_count = 0;
    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(100, unlim).status, os::HeadroomStatus::ok);

    os::FdLimitInfo inverted{};
    inverted.soft_limit = 50;
    inverted.open_fds = 100;
    SEPPIA_TEST_EQ(inverted.fd_headroom(), uint64_t{0});
    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(33, inverted).status, os::HeadroomStatus::insufficient);

    SEPPIA_TEST_EQ(os::check_fd_vma_headroom(os::k_max_checkpoint_shards + 1, unlim).status,
                   os::HeadroomStatus::insufficient);

    test::TempDir tmp("seppia_34_shards");
    for (int i = 1; i <= 34; ++i) {
        char name[64]{};
        std::snprintf(name, sizeof(name), "many-%05d-of-00034.safetensors", i);
        write_st_f32(tmp.child(name), "t" + std::to_string(i), {static_cast<float>(i)});
    }
    const weights::safetensors::Bundle b34(tmp.path());
    SEPPIA_TEST_EQ(b34.size(), std::size_t{34});

    {
        const fs::path trav_dir = tmp.child("st_traversal");
        fs::create_directories(trav_dir);
        test::write_text_file(
            trav_dir / "model.safetensors.index.json",
            R"({"weight_map":{"blk.0.attn_q.weight":"../../etc/passwd"}})");
        SEPPIA_TEST_THROWS((void)weights::safetensors::Bundle(trav_dir), std::runtime_error);
    }

    {
        const fs::path ov_dir = tmp.child("extra_precedence");
        fs::create_directories(ov_dir);
        const fs::path base_g = ov_dir / "base.gguf";
        const fs::path extra_a = ov_dir / "extra_a.gguf";
        const fs::path extra_b = ov_dir / "extra_b.gguf";
        write_bytes(base_g, build_gguf_shard_bytes("blk.0.attn_q.weight", {1.0f, 2.0f}, true));
        write_bytes(extra_a, build_gguf_shard_bytes("blk.0.attn_q.weight", {3.0f, 4.0f}, false));
        write_bytes(extra_b, build_gguf_shard_bytes("blk.0.attn_q.weight", {5.0f, 6.0f}, false));
        const std::array<fs::path, 2> extras = {extra_a, extra_b};
        const weights::checkpoint::Bundle b_ov(base_g, extras, {.allow_override = true});
        const auto vals = b_ov.read_f32("blk.0.attn_q.weight");
        SEPPIA_TEST_EQ(vals.size(), std::size_t{2});
        SEPPIA_TEST_NEAR(vals[0], 5.0f, 1e-6);
        SEPPIA_TEST_NEAR(vals[1], 6.0f, 1e-6);
    }
}

void test_split_gguf_boundary_and_corruption_matrix() {
    auto build_multi_tensor_shard = [](const std::vector<std::pair<std::string, std::vector<float>>>& ts,
                                       bool include_meta, uint64_t split_no, uint64_t split_count,
                                       std::optional<uint64_t> split_tensors,
                                       std::optional<uint64_t> corrupt_last_offset = std::nullopt) {
        uint64_t kv_count = 2 + (include_meta ? 2u : 0u) + (split_tensors.has_value() ? 1u : 0u);
        test::GgufWriter w;
        w.header(ts.size(), kv_count);
        if (include_meta) {
            w.kv_str("general.architecture", "qwen3");
            w.kv_u32("qwen3.context_length", 4096);
        }
        w.kv_header("split.no", weights::gguf::ValueType::uint64);
        w.pod<uint64_t>(split_no);
        w.kv_header("split.count", weights::gguf::ValueType::uint64);
        w.pod<uint64_t>(split_count);
        if (split_tensors.has_value()) {
            w.kv_header("split.tensors.count", weights::gguf::ValueType::uint64);
            w.pod<uint64_t>(*split_tensors);
        }
        for (const auto& [name, vals] : ts) {
            w.add_f32_tensor(name, {static_cast<uint64_t>(vals.size())}, vals);
        }
        w.emit_tensors(32);
        if (corrupt_last_offset.has_value()) {
            const std::size_t off_pos = w.buf.size() -
                                        ts.back().second.size() * sizeof(float);
            std::size_t scan = 24;
            test::GgufWriter header_probe;
            header_probe.header(ts.size(), kv_count);
            if (include_meta) {
                header_probe.kv_str("general.architecture", "qwen3");
                header_probe.kv_u32("qwen3.context_length", 4096);
            }
            header_probe.kv_header("split.no", weights::gguf::ValueType::uint64);
            header_probe.pod<uint64_t>(split_no);
            header_probe.kv_header("split.count", weights::gguf::ValueType::uint64);
            header_probe.pod<uint64_t>(split_count);
            if (split_tensors.has_value()) {
                header_probe.kv_header("split.tensors.count", weights::gguf::ValueType::uint64);
                header_probe.pod<uint64_t>(*split_tensors);
            }
            for (const auto& [name, vals] : ts) {
                header_probe.str(name);
                header_probe.pod<uint32_t>(1);
                header_probe.pod<uint64_t>(static_cast<uint64_t>(vals.size()));
                header_probe.pod<uint32_t>(0);
                scan = header_probe.buf.size();
                header_probe.pod<uint64_t>(0);
            }
            SEPPIA_TEST_CHECK(scan + sizeof(uint64_t) <= off_pos);
            const uint64_t bad = *corrupt_last_offset;
            std::memcpy(w.buf.data() + scan, &bad, sizeof(bad));
        }
        return w.buf;
    };

    for (uint64_t num_shards : {uint64_t{2}, uint64_t{3}}) {
        test::TempDir tmp("seppia_issue500_split_" + std::to_string(num_shards));
        const fs::path dir = tmp.child("valid");
        fs::create_directories(dir);
        std::vector<fs::path> shard_paths;
        std::vector<std::pair<std::string, std::vector<float>>> all_expected;
        const uint64_t total_tensors = num_shards * 2u;

        for (uint64_t s = 0; s < num_shards; ++s) {
            char fname[64]{};
            std::snprintf(fname, sizeof(fname), "split-%05llu-of-%05llu.gguf",
                          static_cast<unsigned long long>(s + 1),
                          static_cast<unsigned long long>(num_shards));
            const fs::path p = dir / fname;
            shard_paths.push_back(p);
            std::vector<float> a(32);
            std::vector<float> b(48);
            for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] = static_cast<float>(s * 1000u + i) * 0.25f - 3.5f;
            }
            for (std::size_t i = 0; i < b.size(); ++i) {
                b[i] = static_cast<float>(s * 2000u + i) * -0.125f + 7.25f;
            }
            const std::string na = "blk." + std::to_string(s) + ".attn_q.weight";
            const std::string nb = "blk." + std::to_string(s) + ".tail_proj.weight";
            const std::vector<std::pair<std::string, std::vector<float>>> shard_ts{{na, a},
                                                                                    {nb, b}};
            write_bytes(p, build_multi_tensor_shard(
                               shard_ts, s == 0, s, num_shards,
                               s == 0 ? std::optional<uint64_t>{total_tensors} : std::nullopt));
            all_expected.emplace_back(na, std::move(a));
            all_expected.emplace_back(nb, std::move(b));
        }

        std::vector<fs::path> open_entries = shard_paths;
        open_entries.push_back(dir);
        for (const fs::path& entry : open_entries) {
            const weights::checkpoint::Bundle bundle(entry);
            SEPPIA_TEST_EQ(bundle.size(), static_cast<std::size_t>(total_tensors));
            for (const auto& [name, expected] : all_expected) {
                const auto* ti = bundle.find(name);
                SEPPIA_TEST_CHECK(ti != nullptr);
                SEPPIA_TEST_EQ(ti->bytes, expected.size() * sizeof(float));
                const std::vector<float> got_f32 = bundle.read_f32(name);
                SEPPIA_TEST_EQ(got_f32.size(), expected.size());
                std::vector<std::byte> got_raw(ti->bytes);
                bundle.read_bytes(name, got_raw.data(), got_raw.size());
                SEPPIA_TEST_EQ(std::memcmp(got_raw.data(), expected.data(), ti->bytes), 0);
                SEPPIA_TEST_EQ(std::memcmp(got_f32.data(), expected.data(), ti->bytes), 0);
            }
        }

        std::vector<std::byte> s2_bytes;
        {
            std::ifstream ifs(shard_paths[1], std::ios::binary);
            const std::string raw_str(std::istreambuf_iterator<char>(ifs), {});
            s2_bytes.resize(raw_str.size());
            std::memcpy(s2_bytes.data(), raw_str.data(), raw_str.size());
        }

        {
            std::vector<std::byte> truncated = s2_bytes;
            truncated.resize(truncated.size() - 16);
            write_bytes(shard_paths[1], truncated);
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);
            write_bytes(shard_paths[1], s2_bytes);
        }

        {
            const std::vector<std::pair<std::string, std::vector<float>>> oob_ts{
                {"blk.1.attn_q.weight", {1.0f, 2.0f, 3.0f, 4.0f}},
                {"blk.1.tail_proj.weight", {5.0f, 6.0f, 7.0f, 8.0f}},
            };
            write_bytes(shard_paths[1],
                        build_multi_tensor_shard(oob_ts, false, 1, num_shards, std::nullopt,
                                                 uint64_t{1} << 40));
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);

            write_bytes(shard_paths[1],
                        build_multi_tensor_shard(oob_ts, false, 1, num_shards, std::nullopt,
                                                 std::numeric_limits<uint64_t>::max() - 8u));
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);
            write_bytes(shard_paths[1], s2_bytes);
        }

        {
            const std::vector<std::pair<std::string, std::vector<float>>> dup_idx_ts{
                {"blk.1.attn_q.weight", {1.0f, 2.0f}},
                {"blk.1.tail_proj.weight", {3.0f, 4.0f}},
            };
            write_bytes(shard_paths[1],
                        build_multi_tensor_shard(dup_idx_ts, false, 0, num_shards, std::nullopt));
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);

            write_bytes(shard_paths[1], build_multi_tensor_shard(dup_idx_ts, false, 1,
                                                                 num_shards + 1u, std::nullopt));
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);
            write_bytes(shard_paths[1], s2_bytes);
        }

        {
            const std::vector<std::pair<std::string, std::vector<float>>> dup_name_ts{
                {"blk.0.attn_q.weight", {1.0f, 2.0f}},
                {"blk.1.tail_proj.weight", {3.0f, 4.0f}},
            };
            write_bytes(shard_paths[1],
                        build_multi_tensor_shard(dup_name_ts, false, 1, num_shards, std::nullopt));
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);
            write_bytes(shard_paths[1], s2_bytes);
        }

        {
            fs::remove(shard_paths.back());
            SEPPIA_TEST_THROWS((void)weights::checkpoint::Bundle(shard_paths[0]), std::runtime_error);
        }
    }
}

struct ScopedCwd {
    fs::path saved;
    explicit ScopedCwd(const fs::path& next) : saved(fs::current_path()) { fs::current_path(next); }
    ~ScopedCwd() noexcept {
        std::error_code ec;
        fs::current_path(saved, ec);
    }
    ScopedCwd(const ScopedCwd&) = delete;
    ScopedCwd& operator=(const ScopedCwd&) = delete;
};

void test_read_meta_and_try_read_meta() {
    static_assert(!std::is_default_constructible_v<weights::checkpoint::GgufMeta>);
    static_assert(std::is_same_v<weights::checkpoint::Meta,
                                 std::variant<weights::checkpoint::GgufMeta, weights::checkpoint::JsonMeta>>);

    const test::TempDir tmp("checkpoint_read_meta");

    SEPPIA_TEST_CHECK(!weights::checkpoint::try_read_meta(tmp.child("does_not_exist")).has_value());
    SEPPIA_TEST_THROWS((void)weights::checkpoint::read_meta(tmp.child("does_not_exist")),
                       std::runtime_error);

    const fs::path empty_dir = tmp.child("empty_dir");
    fs::create_directories(empty_dir);
    SEPPIA_TEST_CHECK(!weights::checkpoint::try_read_meta(empty_dir).has_value());

    const fs::path parent_cfg_dir = tmp.child("parent_with_cfg");
    const fs::path child_no_cfg = parent_cfg_dir / "child";
    fs::create_directories(child_no_cfg);
    test::write_text_file(parent_cfg_dir / "config.json", R"({"model_type":"parent_only"})");
    const fs::path child_st = child_no_cfg / "model.safetensors";
    write_st_f32(child_st, "w", {1.0f});
    SEPPIA_TEST_CHECK(!weights::checkpoint::try_read_meta(child_no_cfg).has_value());
    SEPPIA_TEST_CHECK(!weights::checkpoint::try_read_meta(child_st).has_value());

    const fs::path corrupt_gguf = tmp.child("corrupt.gguf");
    test::write_text_file(corrupt_gguf, "NOT_A_VALID_GGUF_FILE");
    SEPPIA_TEST_THROWS((void)weights::checkpoint::try_read_meta(corrupt_gguf), std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::read_meta(corrupt_gguf), std::runtime_error);

    const fs::path bad_json_dir = tmp.child("bad_json");
    fs::create_directories(bad_json_dir);
    test::write_text_file(bad_json_dir / "config.json", "{ malformed json");
    SEPPIA_TEST_THROWS((void)weights::checkpoint::try_read_meta(bad_json_dir), std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::read_meta(bad_json_dir), std::runtime_error);

    const fs::path valid_gguf = tmp.child("valid.gguf");
    write_bytes(valid_gguf, build_gguf_shard_bytes("blk.0.weight", {2.0f}, true));
    {
        const auto maybe = weights::checkpoint::try_read_meta(valid_gguf);
        SEPPIA_TEST_CHECK(maybe.has_value());
        SEPPIA_TEST_CHECK(std::holds_alternative<weights::checkpoint::GgufMeta>(*maybe));
        const auto& gm = std::get<weights::checkpoint::GgufMeta>(*maybe);
        SEPPIA_TEST_CHECK(gm.path == valid_gguf);
        SEPPIA_TEST_CHECK(gm.gguf != nullptr);
    }

    const fs::path json_dir = tmp.child("json_meta");
    fs::create_directories(json_dir);
    test::write_text_file(json_dir / "config.json", R"({"model_type":"test_config"})");
    test::write_text_file(json_dir / "params.json", R"({"model_type":"test_params"})");
    const fs::path rel_st = json_dir / "model.safetensors";
    write_st_f32(rel_st, "w", {1.0f});
    {
        const std::array<std::string_view, 2> order{"params.json", "config.json"};
        const weights::checkpoint::Meta m = weights::checkpoint::read_meta(json_dir, order);
        SEPPIA_TEST_CHECK(std::holds_alternative<weights::checkpoint::JsonMeta>(m));
        const auto& jm = std::get<weights::checkpoint::JsonMeta>(m);
        SEPPIA_TEST_CHECK(jm.path == json_dir);
        SEPPIA_TEST_CHECK(jm.text.find("test_params") != std::string::npos);
    }
    {
        const ScopedCwd cwd(json_dir);
        const auto maybe = weights::checkpoint::try_read_meta(fs::path("model.safetensors"));
        SEPPIA_TEST_CHECK(maybe.has_value());
        SEPPIA_TEST_CHECK(std::holds_alternative<weights::checkpoint::JsonMeta>(*maybe));
        const auto& jm = std::get<weights::checkpoint::JsonMeta>(*maybe);
        SEPPIA_TEST_CHECK(jm.path == fs::path("."));
        SEPPIA_TEST_CHECK(jm.text.find("test_config") != std::string::npos);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_checkpoint_multipart", [] {
        test_split_gguf_and_hf_symlinks();
        test_split_gguf_metadata_and_override();
        test_safetensors_discovery_and_security();
        test_replaced_checkpoint_keys();
        test_heterogeneous_overlays_and_pack_metadata();
        test_fd_vma_headroom_matrix();
        test_split_gguf_boundary_and_corruption_matrix();
        test_read_meta_and_try_read_meta();
    });
}
