#include "contract_runtime.h"
#include "weights/io/gguf.h"
#include "weights/io/pack_v3.h"
#include "weights/io/safetensors.h"
#include "core/url.h"
#include "image/image.h"
#include "inkling2_chat_fixture.h"
#include "pack_v3_writer.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/jinja.h"
#include "text/pyjson.h"
#include "tier/disk.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

fs::path corpus_root() {
    const fs::path dir(SEPPIA_FUZZ_CORPUS_DIR);
    SEPPIA_TEST_CHECK(fs::is_directory(dir));
    return dir;
}

std::vector<fs::path> list_seeds(const fs::path& dir) {
    SEPPIA_TEST_CHECK(fs::is_directory(dir));
    std::vector<fs::path> out;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    SEPPIA_TEST_CHECK(!out.empty());
    return out;
}

bool is_valid_seed(const fs::path& p) {
    return p.filename().string().starts_with("valid_");
}

std::string read_all_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    SEPPIA_TEST_CHECK(static_cast<bool>(in));
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

template <class Fn>
bool threw_exception(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void emit_m9(std::string_view target, int valid_count, int adv_count,
             std::string_view neg_kind = "exception") {
    SEPPIA_TEST_CHECK(valid_count >= 1);
    SEPPIA_TEST_CHECK(adv_count >= 3);
    test::emit_matrix_ledger("fuzz_corpus_replay", "M9", target, "valid_seeds", true, "roundtrip",
                             valid_count);
    test::emit_matrix_ledger("fuzz_corpus_replay", "M9", target, "adversarial_seeds", false,
                             neg_kind, adv_count);
}

void fuzz_gguf_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        if (is_valid_seed(seed)) {
            const weights::gguf::File f(seed);
            SEPPIA_TEST_CHECK(!f.names().empty());
            for (const std::string& name : f.names()) (void)f.require(name);
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                const weights::gguf::File f(seed);
                for (const std::string& name : f.names()) (void)f.require(name);
            }));
            ++adv;
        }
    }
    emit_m9("gguf", valid, adv);
}

void fuzz_safetensors_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        if (is_valid_seed(seed)) {
            const weights::safetensors::File sf(seed);
            SEPPIA_TEST_CHECK(!sf.names().empty());
            for (const std::string& name : sf.names()) (void)sf.require(name);
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                const weights::safetensors::File sf(seed);
                for (const std::string& name : sf.names()) (void)sf.require(name);
            }));
            ++adv;
        }
    }
    emit_m9("safetensors", valid, adv);
}

void fuzz_binary_containers_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        if (is_valid_seed(seed)) {
            const auto spec = nlohmann::json::parse(read_all_bytes(seed));
            const std::string sec_name = spec.at("section").get<std::string>();
            const std::string payload = spec.at("payload").get<std::string>();
            test::TempDir tmp("fuzz_pack_v3_valid");
            std::vector<std::byte> bytes(payload.size());
            for (std::size_t i = 0; i < payload.size(); ++i) {
                bytes[i] = static_cast<std::byte>(payload[i]);
            }
            const fs::path pack_path = tmp.child("valid.seppia");
            (void)test::write_pack_v3_fixture(
                pack_path, {test::PackSectionSpec{sec_name, std::move(bytes), 0}});
            const weights::pack::PackFile pf(pack_path);
            SEPPIA_TEST_CHECK(pf.verify_all());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                const weights::pack::PackFile pf(seed);
                (void)pf.verify_all();
            }));
            ++adv;
        }
    }
    emit_m9("binary_containers", valid, adv);
}

void fuzz_jinja_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    nlohmann::ordered_json ctx = {
        {"messages", nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}})},
        {"x", 42},
    };
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string src = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const text::JinjaTemplate tpl(src);
            SEPPIA_TEST_CHECK(!tpl.render(ctx).empty());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                const text::JinjaTemplate tpl(src);
                (void)tpl.render(ctx);
            }));
            ++adv;
        }
    }
    emit_m9("jinja", valid, adv);
}

void fuzz_pyjson_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const text::py::Json parsed = text::py::json_loads(raw);
            SEPPIA_TEST_CHECK(parsed.is_object());
            SEPPIA_TEST_CHECK(!text::py::json_dumps(parsed).empty());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] { (void)text::py::json_loads(raw); }));
            ++adv;
        }
    }
    emit_m9("pyjson", valid, adv);
}

void fuzz_json_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const text::py::Json parsed = text::py::json_loads(raw);
            SEPPIA_TEST_CHECK(parsed.is_object());
            SEPPIA_TEST_CHECK(!text::py::json_dumps(parsed).empty());
            if (seed.extension() == ".json") {
                const nlohmann::json strict = nlohmann::json::parse(raw);
                SEPPIA_TEST_CHECK(strict.is_object());
                SEPPIA_TEST_CHECK(!strict.dump().empty());
            } else {
                try {
                    const nlohmann::json ignored = nlohmann::json::parse(raw);
                    (void)ignored;
                } catch (const nlohmann::json::exception&) {
                }
            }
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] { (void)text::py::json_loads(raw); }));
            try {
                const nlohmann::json ignored = nlohmann::json::parse(raw);
                (void)ignored;
            } catch (const nlohmann::json::exception&) {
            }
            ++adv;
        }
    }
    emit_m9("json", valid, adv);
}

void fuzz_http_sse_corpus(const fs::path& dir) {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    test::ContractConfig cfg;
    cfg.model_id = "fuzz-http";
    cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
        throw std::runtime_error("fuzz seed must never trigger generation");
    };
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "fuzz-http";
    test::ContractEngine engine(std::move(cfg));
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client client("127.0.0.1", server.port());
    client.set_read_timeout(5, 0);
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string bytes = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const auto parsed = serve::parse_http_request_head(bytes, 65536, 65536);
            SEPPIA_TEST_CHECK(parsed.status == serve::HttpHeadParseResult::Status::ok);
            ++valid;
        } else if (seed.extension() == ".json") {
            const auto r = client.Post("/v1/chat/completions", bytes, "application/json");
            SEPPIA_TEST_CHECK(r != nullptr);
            SEPPIA_TEST_EQ(r->status, 400);
            ++adv;
        } else {
            (void)serve::parse_http_request_head(bytes, 65536, 65536);
            test::raw_send_and_close(server.port(), bytes);
            ++adv;
        }
    }
    const auto health = client.Get("/health");
    SEPPIA_TEST_CHECK(health != nullptr);
    SEPPIA_TEST_EQ(health->status, 200);
    server.stop();
    emit_m9("http_sse", valid, adv, "http_status");
}

void fuzz_bpe_corpus(const fs::path& dir) {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const auto ids = fmt.tokenizer().encode(raw, false);
            SEPPIA_TEST_CHECK(!ids.empty());
            SEPPIA_TEST_EQ(fmt.tokenizer().decode(ids), raw);
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] { (void)fmt.tokenizer().encode(raw, false); }));
            ++adv;
        }
    }
    emit_m9("bpe", valid, adv);
}

void fuzz_grammar_corpus(const fs::path& dir) {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    text::GrammarCache gf(fmt);
    std::string prefill_txt(models::inkling2::k_message_model);
    prefill_txt.append(models::inkling2::k_content_text);
    const std::vector<int32_t> prefill_ids = fmt.tokenizer().encode(prefill_txt, true);
    const int vocab = fmt.tokenizer().vocab_size();
    const int words = (vocab + 31) / 32;
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            text::ResponseFormat rf{};
            rf.kind = text::ResponseFormatKind::json_schema;
            rf.schema_json = raw;
            auto constraint = gf.create_constraint(rf, prefill_ids);
            SEPPIA_TEST_CHECK(constraint != nullptr && constraint->is_active());
            (void)constraint->fill_bitmask(mask.data(), words);
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                text::ResponseFormat rf{};
                rf.kind = text::ResponseFormatKind::json_schema;
                rf.schema_json = raw;
                auto constraint = gf.create_constraint(rf, prefill_ids);
                if (constraint) (void)constraint->fill_bitmask(mask.data(), words);
            }));
            ++adv;
        }
    }
    emit_m9("grammar", valid, adv);
}

void fuzz_chat_tool_corpus(const fs::path& dir) {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        if (is_valid_seed(seed)) {
            const serve::Json body = serve::Json::parse(raw);
            const serve::ChatRequest req = serve::parse_request(body, fmt, 8192);
            SEPPIA_TEST_CHECK(!req.prompt_ids.empty());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] {
                const serve::Json body = serve::Json::parse(raw);
                (void)serve::parse_request(body, fmt, 8192);
            }));
            ++adv;
        }
    }
    emit_m9("chat_tool", valid, adv);
}

void fuzz_image_exif_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    image::Limits limits{};
    for (const fs::path& seed : list_seeds(dir)) {
        const std::string raw = read_all_bytes(seed);
        std::vector<std::uint8_t> bytes(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) bytes[i] = static_cast<std::uint8_t>(raw[i]);
        if (is_valid_seed(seed)) {
            const image::Image img = image::decode(bytes, limits);
            SEPPIA_TEST_CHECK(img.width_px > 0 && img.height_px > 0 && !img.rgb.empty());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] { (void)image::decode(bytes, limits); }));
            ++adv;
        }
    }
    emit_m9("image_exif", valid, adv);
}

void fuzz_cli_config_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    for (const fs::path& seed : list_seeds(dir)) {
        std::string raw = read_all_bytes(seed);
        while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
        if (is_valid_seed(seed)) {
            const url::ParsedUrl u = url::parse(raw, false);
            SEPPIA_TEST_CHECK(u.scheme == "https" && !u.host.empty());
            ++valid;
        } else {
            SEPPIA_TEST_CHECK(threw_exception([&] { (void)url::parse(raw, false); }));
            ++adv;
        }
    }
    emit_m9("cli_config", valid, adv);
}

void fuzz_disk_kv_corpus(const fs::path& dir) {
    int valid = 0;
    int adv = 0;
    tier::Fingerprint fp{};
    fp.model_hash = 0xD1540001ULL;
    for (const fs::path& seed : list_seeds(dir)) {
        if (is_valid_seed(seed)) {
            const auto spec = nlohmann::json::parse(read_all_bytes(seed));
            test::TempDir tmp("fuzz_disk_kv_valid");
            auto store = tier::disk::open(tmp.path(), 65536, fp);
            tier::Entry e{};
            e.tokens = spec.at("tokens").get<std::vector<int32_t>>();
            const std::size_t sz = spec.at("bytes").get<std::size_t>();
            const std::vector<std::byte> blob(sz, std::byte{0x3C});
            const auto id = tier::disk::put(*store, e, blob);
            SEPPIA_TEST_CHECK(id.has_value());
            std::vector<std::byte> out(sz);
            SEPPIA_TEST_CHECK(tier::disk::get(*store, *id, out) && out == blob);
            ++valid;
        } else {
            test::TempDir tmp("fuzz_disk_kv_adv");
            const std::string raw = read_all_bytes(seed);
            const fs::path dst = tmp.child("0000000000000001_0000000000000002.kv");
            test::write_text_file(dst, raw);
            auto store = tier::disk::open(tmp.path(), 65536, fp);
            SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
            ++adv;
        }
    }
    emit_m9("disk_kv", valid, adv);
}

}  // namespace

int main() {
    return seppia::test::run("fuzz_corpus_replay", [] {
        const fs::path root = corpus_root();
        int target_count = 0;
#define SEPPIA_FUZZ_TARGET(id, corpus_dir, entry_fn) \
    do {                                             \
        entry_fn(root / (corpus_dir));               \
        ++target_count;                              \
    } while (false);
#include "fuzz_registry.inc"
#undef SEPPIA_FUZZ_TARGET
        SEPPIA_TEST_EQ(target_count, 13);
    });
}
