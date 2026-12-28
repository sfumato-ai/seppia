#include "cli/plan_core.h"
#include "weights/io/checkpoint.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "models/common/dflash2_config.h"
#include "weights/qcache.h"
#include "models/common/registry.h"
#include "models/common/vision/probe.h"
#include "plan_fixtures.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;

constexpr uint32_t k_ggml_bf16 = 30u;

struct ScopedCwd {
    fs::path prev;
    explicit ScopedCwd(const fs::path& next) : prev(fs::current_path()) { fs::current_path(next); }
    ~ScopedCwd() {
        std::error_code ec;
        fs::current_path(prev, ec);
    }
    ScopedCwd(const ScopedCwd&) = delete;
    ScopedCwd& operator=(const ScopedCwd&) = delete;
};

void write_minimal_gguf(const fs::path& path, std::string_view arch, uint32_t hidden = 256u,
                        uint32_t layers = 2u, bool with_split = false, uint16_t split_no = 0,
                        uint16_t split_count = 0) {
    const std::vector<std::byte> wdata(static_cast<std::size_t>(hidden) * 8u * sizeof(uint16_t),
                                       std::byte{0x3Cu});
    test::GgufWriter w;
    const std::size_t kv_cnt = 7u + (with_split ? 2u : 0u);
    w.header(1, kv_cnt);
    const std::string pfx = std::string(arch) + ".";
    w.kv_str("general.architecture", arch);
    w.kv_u32(pfx + "embedding_length", hidden);
    w.kv_u32(pfx + "block_count", layers);
    w.kv_u32(pfx + "attention.head_count", 4u);
    w.kv_u32(pfx + "attention.head_count_kv", 2u);
    w.kv_u32(pfx + "attention.key_length", 64u);
    w.kv_u32(pfx + "vocab_size", 1024u);
    if (with_split) {
        w.kv_u32("split.no", static_cast<uint32_t>(split_no));
        w.kv_u32("split.count", static_cast<uint32_t>(split_count));
    }
    const std::array<uint64_t, 2> dims = {hidden, 8u};
    w.add_tensor("token_embd.weight", dims, k_ggml_bf16, wdata);
    w.emit_tensors(32);
    w.write_to(path);
}

void write_mmproj_gguf(const fs::path& path, uint32_t out_hidden) {
    const std::vector<std::byte> data(static_cast<std::size_t>(out_hidden) * 4u * sizeof(uint16_t),
                                      std::byte{0x3Cu});
    test::GgufWriter w;
    w.header(1, 3);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_u32("clip.vision.projection_dim", out_hidden);
    const std::array<uint64_t, 2> dims = {4u, out_hidden};
    w.add_tensor("v.proj.weight", dims, k_ggml_bf16, data);
    w.emit_tensors(32);
    w.write_to(path);
}

cli::PlanHardware make_dummy_hw() {
    return cli::PlanHardware{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host(),
                             true};
}

void test_repo_layouts_sidecars_and_cwd_relative() {
    test::TempDir tmp("seppia_repo_layouts");

    {
        const fs::path repo = tmp.child("unsloth_direct");
        fs::create_directories(repo);
        test::write_text_file(repo / "config.json", R"({"model_type":"qwen3_5"})");
        write_minimal_gguf(repo / "Qwen3.5-Q4_K_M.gguf", "qwen35");
        write_mmproj_gguf(repo / "Qwen3.5-mmproj-BF16.gguf", 256u);
        write_minimal_gguf(repo / "Qwen3.5-mtp.gguf", "qwen35");
        write_minimal_gguf(repo / "dflash-BF16.gguf", "qwen35");
        write_minimal_gguf(repo / "dspark-F16.gguf", "qwen35");
        write_minimal_gguf(repo / "ple-Q8_0.gguf", "qwen35");

        const fs::path resolved = weights::checkpoint::resolve_model_path(repo);
        SEPPIA_TEST_EQ(resolved.filename().string(), std::string("Qwen3.5-Q4_K_M.gguf"));
        SEPPIA_TEST_CHECK(weights::checkpoint::is_sidecar_gguf("qwen3.5-mmproj-bf16.gguf"));
        SEPPIA_TEST_CHECK(weights::checkpoint::is_sidecar_gguf("qwen3.5-mtp.gguf"));
        SEPPIA_TEST_CHECK(weights::checkpoint::is_sidecar_gguf("dflash-bf16.gguf"));
        SEPPIA_TEST_CHECK(weights::checkpoint::is_sidecar_gguf("dspark-f16.gguf"));
        SEPPIA_TEST_CHECK(weights::checkpoint::is_sidecar_gguf("ple-q8_0.gguf"));
        SEPPIA_TEST_CHECK(!weights::checkpoint::is_sidecar_gguf("qwen3.5-q4_k_m.gguf"));
    }

    {
        const fs::path repo = tmp.child("unsloth_nested_shards");
        const fs::path qdir = repo / "UD-Q4_K_XL";
        fs::create_directories(qdir);
        test::write_text_file(repo / "config.json", R"({"model_type":"qwen3_5"})");
        {
            nlohmann::json vocab_obj = nlohmann::json::object();
            int next_id = 0;
            int extra_cp = 256;
            for (int b = 0; b < 256; ++b) {
                const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
                const int cp = direct ? b : extra_cp++;
                std::string sym;
                if (cp < 0x80) {
                    sym.push_back(static_cast<char>(cp));
                } else {
                    sym.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    sym.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
                vocab_obj[sym] = next_id++;
            }
            const nlohmann::json tok_json = {
                {"model",
                 {{"type", "BPE"},
                  {"vocab", std::move(vocab_obj)},
                  {"merges", nlohmann::json::array()}}},
                {"pre_tokenizer",
                 {{"type", "Sequence"},
                  {"pretokenizers",
                   nlohmann::json::array(
                       {{{"type", "Split"},
                         {"pattern",
                          {{"Regex",
                            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                            "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                            "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
                         {"behavior", "Isolated"},
                         {"invert", false}},
                        {{"type", "ByteLevel"},
                         {"add_prefix_space", false},
                         {"use_regex", false}}})}}},
                {"decoder", {{"type", "ByteLevel"}}},
                {"added_tokens",
                 nlohmann::json::array(
                     {{{"id", 256}, {"content", "<|im_end|>"}, {"special", true}}})},
            };
            test::write_text_file(repo / "tokenizer.json", tok_json.dump());
        }
        test::write_text_file(repo / "chat_template.jinja",
                              "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}");
        write_minimal_gguf(qdir / "model-00001-of-00003.gguf", "qwen35", 256u, 2u, true, 0, 3);
        write_minimal_gguf(qdir / "model-00002-of-00003.gguf", "qwen35", 256u, 2u, true, 1, 3);
        write_minimal_gguf(qdir / "model-00003-of-00003.gguf", "qwen35", 256u, 2u, true, 2, 3);

        const fs::path resolved = weights::checkpoint::resolve_model_path(repo);
        SEPPIA_TEST_EQ(resolved.filename().string(), std::string("model-00001-of-00003.gguf"));

        const auto parent_tpl = weights::checkpoint::read_optional_meta_text(resolved, "chat_template.jinja");
        SEPPIA_TEST_CHECK(parent_tpl.has_value());
        SEPPIA_TEST_CHECK(parent_tpl->find("messages") != std::string::npos);

        const models::Family* q35 = models::find_family(models::ArchFamily::qwen35);
        SEPPIA_TEST_CHECK(q35 != nullptr);
        const text::ChatFormat cf = text::ChatFormat::load(resolved, q35->chat_dialect());
        const nlohmann::ordered_json msgs = nlohmann::ordered_json::array(
            {{{"role", "user"}, {"content", "hi"}}});
        const text::RenderedPrompt rp = cf.render(msgs, nullptr, text::ChatOptions{});
        SEPPIA_TEST_EQ(rp.text, std::string("user:hi\n"));
    }

    {
        const fs::path repo = tmp.child("params_json_gguf");
        fs::create_directories(repo);
        test::write_text_file(repo / "params.json", R"({"dim":256,"n_layers":2})");
        write_minimal_gguf(repo / "model-Q4_K_M.gguf", "nemochonk");
        const fs::path resolved = weights::checkpoint::resolve_model_path(repo);
        SEPPIA_TEST_EQ(resolved.filename().string(), std::string("model-Q4_K_M.gguf"));
    }

    {
        const fs::path repo = tmp.child("real_safetensors");
        fs::create_directories(repo);
        test::write_text_file(repo / "config.json", R"({"model_type":"qwen3_5"})");
        const std::vector<std::byte> b(32, std::byte{0});
        const weights::safetensors::WriteTensor t{"model.embed_tokens.weight", weights::Storage::bf16,
                                         {4, 4}, b};
        weights::safetensors::write_file(repo / "model.safetensors", std::span(&t, 1));
        write_minimal_gguf(repo / "side_copy.gguf", "qwen35");
        const fs::path resolved = weights::checkpoint::resolve_model_path(repo);
        SEPPIA_TEST_EQ(resolved, repo);
    }

    {
        const fs::path rank_dir = tmp.child("rank_sidecars");
        fs::create_directories(rank_dir);
        write_minimal_gguf(rank_dir / "model-Q4_K_M.gguf", "qwen35");
        write_mmproj_gguf(rank_dir / "x-mmproj-F32.gguf", 256u);
        write_mmproj_gguf(rank_dir / "x-mmproj-Q8_0.gguf", 256u);
        write_mmproj_gguf(rank_dir / "x-mmproj-F16.gguf", 256u);
        write_mmproj_gguf(rank_dir / "x-mmproj-BF16.gguf", 256u);
        const auto cands = weights::checkpoint::discover_sidecar_ggufs(
            rank_dir / "model-Q4_K_M.gguf", &weights::checkpoint::is_mmproj_gguf);
        SEPPIA_TEST_EQ(cands.size(), std::size_t{4});
        SEPPIA_TEST_EQ(cands[0].filename().string(), std::string("x-mmproj-BF16.gguf"));
        SEPPIA_TEST_EQ(cands[1].filename().string(), std::string("x-mmproj-F16.gguf"));
        SEPPIA_TEST_EQ(cands[2].filename().string(), std::string("x-mmproj-Q8_0.gguf"));
        SEPPIA_TEST_EQ(cands[3].filename().string(), std::string("x-mmproj-F32.gguf"));
    }

    {
        const fs::path rel_dir = tmp.child("cwd_rel");
        fs::create_directories(rel_dir);
        test::write_text_file(rel_dir / "chat_template.jinja", "REL_OK");
        write_minimal_gguf(rel_dir / "local_model.gguf", "qwen35");
        write_mmproj_gguf(rel_dir / "local-mmproj-BF16.gguf", 256u);
        ScopedCwd cwd(rel_dir);
        const auto txt = weights::checkpoint::read_optional_meta_text("local_model.gguf",
                                                             "chat_template.jinja");
        SEPPIA_TEST_CHECK(txt.has_value() && *txt == "REL_OK");
        const auto cands =
            weights::checkpoint::discover_sidecar_ggufs("local_model.gguf", &weights::checkpoint::is_mmproj_gguf);
        SEPPIA_TEST_EQ(cands.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cands[0].filename().string(), std::string("local-mmproj-BF16.gguf"));
    }

    {
        const fs::path shared_root = tmp.child("colliding_root");
        const fs::path child = shared_root / "muse_child";
        fs::create_directories(child);
        write_mmproj_gguf(shared_root / "parent-mmproj-BF16.gguf", 2048u);
        const fs::path parent_df = shared_root / "DFlash2";
        fs::create_directories(parent_df);
        test::write_text_file(
            parent_df / "config.json",
            R"({"architectures":["DFlash2DraftModel"],"hidden_size":2048,"intermediate_size":4096,
                "num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
                "vocab_size":248320,"num_target_layers":40,
                "dflash_config":{"block_size":8,"mask_token_id":1,"selector_rank":16,"selector_top_k":16,"target_layer_ids":[0,3]}})");
        const std::vector<std::byte> df_b(64, std::byte{0});
        const weights::safetensors::WriteTensor df_t{"fc.weight", weights::Storage::bf16, {4, 8}, df_b};
        weights::safetensors::write_file(parent_df / "model.safetensors", std::span(&df_t, 1));

        const fs::path child_gguf = child / "muse.gguf";
        write_minimal_gguf(child_gguf, "muse_glimmer", 256u, 2u);
        const models::DetectedModel det = models::detect_model(child_gguf);
        SEPPIA_TEST_EQ(det.family, models::ArchFamily::muse_glimmer);
        const auto* fam = models::find_family(det.family);
        SEPPIA_TEST_CHECK(fam != nullptr);
        SEPPIA_TEST_CHECK(
            !models::vision::find_compatible_mmproj(child_gguf, det.config).has_value());
        SEPPIA_TEST_CHECK(
            !dflash2::discover_checkpoint(child_gguf, &det.config, fam->matches_arch).has_value());
    }
}

void test_unsupported_archs_and_sentencepiece_errors() {
    test::TempDir tmp("seppia_unsupported_archs");

    for (const auto& [arch, expected_family] : {
             std::pair{"llama", models::ArchFamily::llama},
             std::pair{"qwen3", models::ArchFamily::qwen3},
             std::pair{"gemma", models::ArchFamily::gemma},
             std::pair{"totally_made_up_arch", models::ArchFamily::unknown},
         }) {
        const fs::path p = tmp.child(std::string(arch) + ".gguf");
        write_minimal_gguf(p, arch);
        const models::DetectedModel det = models::detect_model(p);
        SEPPIA_TEST_EQ(det.family, expected_family);
        SEPPIA_TEST_CHECK(!models::has_runtime(det.family));

        Options opts{};
        opts.model_path = p;
        std::ostringstream out;
        std::ostringstream err;
        const int rc = cli::run_plan_options(
            opts, true, [](const Options&) { return make_dummy_hw(); }, out, err);
        SEPPIA_TEST_CHECK(rc != 0);
        SEPPIA_TEST_CHECK(!err.str().empty());
    }

    const fs::path sp_gguf = tmp.child("sentencepiece.gguf");
    {
        test::GgufWriter w;
        w.header(0, 3);
        w.kv_str("general.architecture", "qwen35");
        w.kv_str("tokenizer.ggml.model", "llama");
        const std::vector<std::string> sp_toks = {"<unk>", "<s>", "</s>", "hello"};
        w.kv_str_array("tokenizer.ggml.tokens", sp_toks);
        w.emit_tensors(32);
        w.write_to(sp_gguf);
    }
    bool threw_sp = false;
    try {
        const weights::gguf::File gf(sp_gguf);
        (void)text::Tokenizer::from_gguf(gf);
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        threw_sp = msg.find("SentencePiece") != std::string::npos ||
                   msg.find("unsupported") != std::string::npos;
    }
    SEPPIA_TEST_CHECK(threw_sp);
}

void test_hf_hub_traversal_and_aborted_snapshot_fallback() {
    test::TempDir tmp("seppia_hf_hub_sec");
    const fs::path hf_home = tmp.child("hf_home");
    const fs::path hub = hf_home / "hub";
    const fs::path repo_dir = hub / "models--acme--demo";
    const fs::path good_snap = repo_dir / "snapshots" / "0123456789abcdef0123456789abcdef01234567";
    const fs::path empty_snap = repo_dir / "snapshots" / "fedcba9876543210fedcba9876543210fedcba98";
    fs::create_directories(good_snap);
    fs::create_directories(empty_snap);
    fs::create_directories(repo_dir / "refs");

    write_minimal_gguf(good_snap / "demo-Q4_K_M.gguf", "qwen35");
    test::write_text_file(empty_snap / "partial.incomplete", "aborted");

    const auto now = fs::file_time_type::clock::now();
    fs::last_write_time(good_snap, now - std::chrono::seconds(60));
    fs::last_write_time(empty_snap, now);

    test::ScopedEnv env_hf("HF_HOME", hf_home.string().c_str());
    test::ScopedEnv env_hub("HF_HUB_CACHE", "");

    const fs::path ok = weights::checkpoint::resolve_model_path("acme/demo");
    SEPPIA_TEST_EQ(ok, good_snap / "demo-Q4_K_M.gguf");

    test::write_text_file(repo_dir / "refs" / "main", "fedcba9876543210fedcba9876543210fedcba98\n");
    const fs::path ok_after_aborted_ref = weights::checkpoint::resolve_model_path("acme/demo");
    SEPPIA_TEST_EQ(ok_after_aborted_ref, good_snap / "demo-Q4_K_M.gguf");

    test::write_text_file(repo_dir / "refs" / "evil", "../../outside");
    SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path("acme/demo@evil"), std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path("acme/demo@../escape"),
                       std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path("acme/demo/../escape.gguf"),
                       std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path("acme/demo//etc/passwd"),
                       std::runtime_error);
    SEPPIA_TEST_THROWS((void)weights::checkpoint::resolve_model_path("../acme/demo"), std::runtime_error);
}

void test_qcache_8thread_corrupt_recovery_and_fingerprint() {
    test::TempDir tmp("seppia_qcache_mt");
    const fs::path cache_dir = tmp.child("qcache_dir");
    fs::create_directories(cache_dir);

    const fs::path repo = tmp.child("fp_repo");
    fs::create_directories(repo);
    test::write_text_file(repo / "config.json", R"({"model_type":"qwen3_5"})");
    const fs::path gguf_path = repo / "model-Q4_K_M.gguf";
    write_minimal_gguf(gguf_path, "qwen35");
    const uint64_t fp_dir = weights::qcache::fingerprint(repo);
    const uint64_t fp_file = weights::qcache::fingerprint(gguf_path);
    SEPPIA_TEST_CHECK(fp_dir != 0);
    SEPPIA_TEST_EQ(fp_dir, fp_file);

    const uint64_t ckey = weights::qcache::key(fp_file, weights::QuantFormat::fp8);
    const fs::path target = weights::qcache::path(cache_dir, ckey);
    const fs::path stale_tmp = fs::path(target.string() + ".tmp.99999");
    test::write_text_file(target, "CORRUPT_QCACHE_HEADER_BYTES");
    test::write_text_file(stale_tmp, "STALE_ORPHAN_TEMP");

    SEPPIA_TEST_CHECK(!weights::qcache::load(target, ckey).has_value());
    std::error_code ec;
    SEPPIA_TEST_CHECK(!fs::exists(stale_tmp, ec));

    std::vector<std::byte> data_payload(4096);
    std::vector<std::byte> scale_payload(256);
    for (std::size_t i = 0; i < data_payload.size(); ++i) {
        data_payload[i] = static_cast<std::byte>((i * 29u + 7u) & 0xFFu);
    }
    for (std::size_t i = 0; i < scale_payload.size(); ++i) {
        scale_payload[i] = static_cast<std::byte>((i * 13u + 3u) & 0xFFu);
    }
    const std::array<weights::qcache::TensorBlob, 1> blobs{{
        {
            .role = 1u,
            .layer = 0,
            .format = weights::QuantFormat::fp8,
            .rows = 64,
            .cols = 64,
            .data = data_payload,
            .scales = scale_payload,
        },
    }};

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&] {
            try {
                gate.arrive_and_wait();
                for (int iter = 0; iter < 6; ++iter) {
                    if (!weights::qcache::save(target, ckey, blobs)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const auto arch = weights::qcache::load(target, ckey);
                    if (!arch.has_value()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const weights::qcache::EntryView* ev = arch->find(1u, 0);
                    if (ev == nullptr || ev->data_bytes != data_payload.size() ||
                        ev->scales_bytes != scale_payload.size() ||
                        std::memcmp(ev->data, data_payload.data(), data_payload.size()) != 0 ||
                        std::memcmp(ev->scales, scale_payload.data(), scale_payload.size()) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    SEPPIA_TEST_EQ(failures.load(), 0);

    int leftover_temps = 0;
    for (const auto& entry : fs::directory_iterator(cache_dir, ec)) {
        if (entry.path().filename().string().find(".qcache.tmp.") != std::string::npos) {
            ++leftover_temps;
        }
    }
    SEPPIA_TEST_EQ(leftover_temps, 0);
}

}  // namespace

int main() {
    return seppia::test::run("models_real_repo_layouts", [] {
        test_repo_layouts_sidecars_and_cwd_relative();
        test_unsupported_archs_and_sentencepiece_errors();
        test_hf_hub_traversal_and_aborted_snapshot_fallback();
        test_qcache_8thread_corrupt_recovery_and_fingerprint();
    });
}
