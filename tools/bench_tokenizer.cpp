#include "core/math.h"
#include "core/os.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
using Json = nlohmann::json;

struct CorpusSpec {
    const char* name;
    std::string_view unit;
};

constexpr std::array<CorpusSpec, 4> k_corpora = {{
    {"prose",
     "The quick brown fox jumps over the lazy dog while systems engineers measure latency, "
     "throughput, cache locality, and prefix stability across multi-turn prompts. "
     "It's clear that they're not going to accept regressions; we've verified every boundary "
     "and we'll keep decoding exact in 2026.\n"},
    {"cpp_html",
     "template <typename T, typename U>\n"
     "std::vector<std::pair<T, U>> merge_sorted(const std::vector<T>& lhs, const std::vector<U>& rhs) {\n"
     "    if (lhs.size() < rhs.size() && lhs.size() < 1024) return {};\n"
     "    return std::vector<std::pair<T, U>>{};\n"
     "}\n"
     "<div class=\"card\"><span data-id=\"42\">a < b && c < d</span><a href=\"/x\">go</a></div>\n"},
    {"cjk_emoji",
     "高性能分词器需要在多核处理器上保持前缀一致性。日本語と한국어のテスト 1234567890 "
     "cafe\xCC\x81 A\xE4\xB8\xAD" "B \xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D"
     "\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD\n"},
    {"min_json",
     "{\"id\":123456789,\"ok\":true,\"name\":\"alpha_beta\",\"tags\":[\"fast\",\"exact\"],"
     "\"nested\":{\"count\":42,\"ratio\":0.9875,\"flag\":false},\"empty\":null},"},
}};

std::string build_corpus(std::string_view unit, std::size_t target_bytes) {
    std::string out;
    out.reserve(target_bytes + unit.size());
    while (out.size() < target_bytes) out.append(unit);
    if (out.size() > target_bytes) out.resize(target_bytes);
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0x80u) out.pop_back();
    if (!out.empty() && static_cast<unsigned char>(out.back()) >= 0xC0u) out.pop_back();
    return out;
}

Tokenizer build_synthetic_tokenizer() {
    std::array<std::string, 256> syms;
    std::int32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        syms[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next++);
    }
    auto to_bl = [&](std::string_view raw) {
        std::string s;
        for (char c : raw) s += syms[static_cast<unsigned char>(c)];
        return s;
    };

    Json vocab = Json::object();
    std::vector<std::string> merges;
    std::int32_t next_id = 0;
    for (int b = 0; b < 256; ++b) vocab[syms[static_cast<std::size_t>(b)]] = next_id++;
    auto add_merge = [&](std::string_view l, std::string_view r) {
        const std::string ls = to_bl(l);
        const std::string rs = to_bl(r);
        vocab[ls + rs] = next_id++;
        merges.push_back(ls + " " + rs);
    };
    const std::array<std::pair<std::string_view, std::string_view>, 24> k_pairs = {{
        {" ", "t"}, {" t", "h"}, {" th", "e"}, {" ", "a"}, {" a", "n"}, {" an", "d"},
        {"i", "n"}, {"in", "g"}, {"e", "r"}, {"t", "i"}, {"ti", "o"}, {"tio", "n"},
        {"s", "t"}, {"st", "d"}, {" ", "s"}, {" ", "c"}, {" ", "p"}, {" ", "m"},
        {"1", "2"}, {"12", "3"}, {" ", " "}, {"  ", "  "}, {"t", "r"}, {"tr", "u"},
    }};
    for (const auto& [l, r] : k_pairs) add_merge(l, r);

    Json added = Json::array();
    for (int i = 0; i < 2048; ++i) {
        added.push_back({
            {"id", next_id++},
            {"content", "<|special_tok_" + std::to_string(i) + "|>"},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", true},
        });
    }

    const std::string pattern =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    Json root = {
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", pattern}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", vocab},
          {"merges", merges}}},
    };
    return Tokenizer::from_json(root.dump());
}

struct SizeSpec {
    const char* label;
    std::size_t bytes;
};

constexpr std::array<SizeSpec, 3> k_default_sizes = {{
    {"16K", 64u * 1024u},
    {"128K", 512u * 1024u},
    {"1M", 4096u * 1024u},
}};

std::uint64_t hash_ids(std::span<const int32_t> ids) noexcept {
    return math::fnv1a64(ids.data(), ids.size() * sizeof(int32_t));
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--synthetic | --model <path>] [--runs N] [--size 16K|128K|1M|all] "
                 "[--special | --no-special] [--decode]\n",
                 argv0);
}

}  // namespace

int main(int argc, char** argv) {
    bool use_synthetic = false;
    std::string model_path;
    int runs = 5;
    std::string size_filter = "all";
    bool with_special = true;
    bool bench_decode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--synthetic") {
            use_synthetic = true;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--size" && i + 1 < argc) {
            size_filter = argv[++i];
        } else if (arg == "--special") {
            with_special = true;
        } else if (arg == "--no-special") {
            with_special = false;
        } else if (arg == "--decode") {
            bench_decode = true;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!use_synthetic && model_path.empty()) use_synthetic = true;

    const auto load_t0 = std::chrono::steady_clock::now();
    const Tokenizer tok =
        use_synthetic ? build_synthetic_tokenizer() : Tokenizer::load(os::path_from_utf8(model_path));
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_t0).count();

    std::printf("model=%s vocab=%zu added=%zu load_ms=%.1f special=%d\n",
                use_synthetic ? "synthetic" : model_path.c_str(), tok.vocab_size(),
                tok.added_tokens().size(), load_ms, with_special ? 1 : 0);
    std::printf("%-6s %-10s %10s %10s %10s %10s %10s %18s\n", "size", "corpus", "bytes", "tokens",
                "med_ms", "MB/s", "Mtok/s", "ids_fnv1a64");

    for (const SizeSpec& sz : k_default_sizes) {
        if (size_filter != "all" && size_filter != sz.label) continue;
        for (const CorpusSpec& c : k_corpora) {
            const std::string text = build_corpus(c.unit, sz.bytes);
            std::vector<int32_t> ids = tok.encode(text, with_special);
            const std::uint64_t digest = hash_ids(ids);
            std::vector<double> times_ms;
            times_ms.reserve(static_cast<std::size_t>(runs));
            for (int r = 0; r < runs; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<int32_t> cur = tok.encode(text, with_special);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
                if (cur.size() != ids.size() || hash_ids(cur) != digest) {
                    std::fprintf(stderr, "NON-DETERMINISTIC ENCODE on %s/%s!\n", sz.label, c.name);
                    return 1;
                }
                times_ms.push_back(ms);
            }
            std::sort(times_ms.begin(), times_ms.end());
            const double med_ms = times_ms[times_ms.size() / 2];
            const double mb_s = (static_cast<double>(text.size()) / (1024.0 * 1024.0)) / (med_ms / 1000.0);
            const double mtok_s = (static_cast<double>(ids.size()) / 1e6) / (med_ms / 1000.0);
            std::printf("%-6s %-10s %10zu %10zu %10.3f %10.2f %10.2f   %016llx\n", sz.label, c.name,
                        text.size(), ids.size(), med_ms, mb_s, mtok_s,
                        static_cast<unsigned long long>(digest));

            if (bench_decode) {
                std::string dec = tok.decode(ids);
                std::vector<double> dtimes_ms;
                dtimes_ms.reserve(static_cast<std::size_t>(runs));
                for (int r = 0; r < runs; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string cur = tok.decode(ids);
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                            .count();
                    if (cur.size() != dec.size()) return 1;
                    dtimes_ms.push_back(ms);
                }
                std::sort(dtimes_ms.begin(), dtimes_ms.end());
                const double dmed = dtimes_ms[dtimes_ms.size() / 2];
                const double dmb_s = (static_cast<double>(dec.size()) / (1024.0 * 1024.0)) / (dmed / 1000.0);
                std::printf("  decode %-6s %-10s %10zu bytes %10.3f ms %10.2f MB/s\n", sz.label,
                            c.name, dec.size(), dmed, dmb_s);
            }
        }
    }
    return 0;
}
