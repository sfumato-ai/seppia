#include "core/host/log.h"
#include "models/common/registry.h"
#include "test_support.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;

void write_u32(std::vector<std::byte>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_u64(std::vector<std::byte>& buf, uint64_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_f32(std::vector<std::byte>& buf, float v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_gguf_str(std::vector<std::byte>& buf, std::string_view s) {
    write_u64(buf, static_cast<uint64_t>(s.size()));
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    buf.insert(buf.end(), p, p + s.size());
}

void write_kv_str(std::vector<std::byte>& buf, std::string_view k, std::string_view v) {
    write_gguf_str(buf, k);
    write_u32(buf, 8u);
    write_gguf_str(buf, v);
}

void write_kv_u32(std::vector<std::byte>& buf, std::string_view k, uint32_t v) {
    write_gguf_str(buf, k);
    write_u32(buf, 4u);
    write_u32(buf, v);
}

void write_kv_f32(std::vector<std::byte>& buf, std::string_view k, float v) {
    write_gguf_str(buf, k);
    write_u32(buf, 6u);
    write_f32(buf, v);
}

void write_synthetic_gguf(const std::filesystem::path& path, std::string_view arch) {
    std::vector<std::byte> buf;
    const char magic[4] = {'G', 'G', 'U', 'F'};
    buf.insert(buf.end(), reinterpret_cast<const std::byte*>(magic),
               reinterpret_cast<const std::byte*>(magic) + 4);
    write_u32(buf, 3u);
    write_u64(buf, 0u);
    write_u64(buf, 7u);

    const std::string pfx = std::string(arch) + ".";
    write_kv_str(buf, "general.architecture", arch);
    write_kv_u32(buf, pfx + "block_count", 28u);
    write_kv_u32(buf, pfx + "embedding_length", 2048u);
    write_kv_u32(buf, pfx + "attention.head_count", 16u);
    write_kv_u32(buf, pfx + "attention.head_count_kv", 8u);
    write_kv_u32(buf, pfx + "feed_forward_length", 6144u);
    write_kv_f32(buf, pfx + "rope.freq_base", 1000000.0f);

    while (buf.size() % 32 != 0) buf.push_back(std::byte{0});

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    SEPPIA_TEST_CHECK(f.good());
}

void test_classify_arch() {
    SEPPIA_TEST_EQ(models::classify_arch("inkling2"), models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("inkling2_loop"), models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("Inkling2ForConditionalGeneration"),
                   models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("qwen3"), models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(models::classify_arch("Qwen3MoeForCausalLM"), models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(models::classify_arch("llama"), models::ArchFamily::llama);
    SEPPIA_TEST_EQ(models::classify_arch("gemma3"), models::ArchFamily::gemma);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v3"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("unknown_arch"), models::ArchFamily::unknown);
}

void test_detect_config_json() {
    const auto tmp = std::filesystem::temp_directory_path() / "seppia_test_registry_json";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    {
        std::ofstream f(tmp / "config.json");
        f << R"({"model_type":"inkling2","hidden_size":2304,"num_hidden_layers":24,"vision_config":{"hidden_size":1024}})";
    }
    const models::DetectedModel ink = models::detect_model(tmp);
    SEPPIA_TEST_EQ(ink.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(ink.config.hidden, 2304);
    SEPPIA_TEST_EQ(ink.config.num_layers, 24);
    SEPPIA_TEST_EQ(ink.config.num_visits, 48);
    SEPPIA_TEST_CHECK(ink.config.has_vision);

    {
        std::ofstream f(tmp / "config.json");
        f << R"({"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":9728,"vocab_size":151936,"rope_theta":1000000.0,"rms_norm_eps":1e-6})";
    }
    const models::DetectedModel q3 = models::detect_model(tmp);
    SEPPIA_TEST_EQ(q3.family, models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(q3.config.hidden, 2560);
    SEPPIA_TEST_EQ(q3.config.num_layers, 36);
    SEPPIA_TEST_EQ(q3.config.q_heads, 32);
    SEPPIA_TEST_EQ(q3.config.kv_heads, 8);
    SEPPIA_TEST_EQ(q3.config.head_dim, 128);
    SEPPIA_TEST_EQ(q3.config.inter_size, 9728);
    SEPPIA_TEST_EQ(q3.config.vocab_size, 151936);
    SEPPIA_TEST_EQ(q3.config.rope_kind, RopeKind::neox);

    bool threw = false;
    try {
        models::RuntimeConfig rc{};
        rc.model_path = tmp;
        (void)models::open_model(rc, edit::Plan{});
    } catch (const std::runtime_error& e) {
        SEPPIA_TEST_CHECK(std::string_view(e.what()).find("qwen3") != std::string_view::npos);
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);

    std::filesystem::remove_all(tmp);
}

void test_detect_gguf() {
    const auto tmp = std::filesystem::temp_directory_path() / "seppia_test_registry_gguf";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    const auto qwen_path = tmp / "qwen3_test.gguf";
    write_synthetic_gguf(qwen_path, "qwen3");
    const models::DetectedModel q3 = models::detect_model(qwen_path);
    SEPPIA_TEST_EQ(q3.family, models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(q3.arch_name, std::string("qwen3"));
    SEPPIA_TEST_EQ(q3.config.num_layers, 28);
    SEPPIA_TEST_EQ(q3.config.hidden, 2048);
    SEPPIA_TEST_EQ(q3.config.q_heads, 16);
    SEPPIA_TEST_EQ(q3.config.kv_heads, 8);
    SEPPIA_TEST_EQ(q3.config.head_dim, 128);
    SEPPIA_TEST_EQ(q3.config.inter_size, 6144);

    const auto ink_path = tmp / "inkling_test.gguf";
    write_synthetic_gguf(ink_path, "inkling2_loop");
    const models::DetectedModel ink = models::detect_model(ink_path);
    SEPPIA_TEST_EQ(ink.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(ink.config.num_visits, 48);

    std::filesystem::remove_all(tmp);
}

void test_log_ring_buffer() {
    log::clear_recent();
    for (int i = 0; i < 250; ++i) {
        log::info("ring_msg_" + std::to_string(i));
    }
    const auto entries = log::recent(200);
    SEPPIA_TEST_EQ(entries.size(), std::size_t{200});
    SEPPIA_TEST_EQ(entries.front().message, std::string("ring_msg_50"));
    SEPPIA_TEST_EQ(entries.back().message, std::string("ring_msg_249"));
    SEPPIA_TEST_CHECK(!entries.back().time.empty());
    SEPPIA_TEST_EQ(entries.back().level, std::string("info"));

    const auto tail5 = log::recent(5);
    SEPPIA_TEST_EQ(tail5.size(), std::size_t{5});
    SEPPIA_TEST_EQ(tail5.front().message, std::string("ring_msg_245"));
}

}

int main() {
    return seppia::test::run("models_registry", [] {
        test_classify_arch();
        test_detect_config_json();
        test_detect_gguf();
        test_log_ring_buffer();
    });
}
