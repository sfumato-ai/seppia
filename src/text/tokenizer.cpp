#include "text/tokenizer.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/string_map.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace seppia::text {
namespace {

using Json = nlohmann::json;
using StringIdMap = seppia::StringMap<std::int32_t>;
namespace uni = unicode;

constexpr std::string_view k_o200k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_contraction_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_cjk_num_stage0_pattern = "\\p{N}{1,3}";

constexpr std::int32_t k_gguf_token_control = 3;
constexpr std::int32_t k_gguf_token_user_defined = 4;
constexpr std::int32_t k_gguf_token_unused = 5;
constexpr std::int32_t k_max_tiktoken_id = 16 * 1024 * 1024;
constexpr std::uint64_t k_vacant_key = 1ULL;
constexpr std::uint16_t k_empty_bucket = 0xFFFFu;

std::uint64_t fast_hash_bytes(const char* data, std::size_t len) noexcept {
    std::uint64_t h =
        0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    std::size_t off = 0;
    while (off + 8u <= len) {
        std::uint64_t w = 0;
        std::memcpy(&w, data + off, 8u);
        h = std::rotl(h ^ (w * 0x94D049BB133111EBULL), 27) * 0xBF58476D1CE4E5B9ULL;
        off += 8u;
    }
    if (off < len) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, data + off, len - off);
        h ^= tail * 0x94D049BB133111EBULL;
    }
    return math::fmix64(h);
}

std::uint64_t pack_key_and_hash(std::string_view sv, std::uint64_t& hash_out) noexcept {
    const std::size_t len = sv.size();
    if (len <= 7u) {
        std::uint64_t w = 0;
        if (len > 0u) std::memcpy(&w, sv.data(), len);
        const std::uint64_t key = (static_cast<std::uint64_t>(len) << 56U) | w;
        hash_out = math::fmix64(key);
        return key;
    }
    const std::uint64_t h = fast_hash_bytes(sv.data(), len);
    hash_out = h;
    const std::uint64_t tag = std::min<std::uint64_t>(len, 255ULL);
    return (tag << 56U) | (h & 0x00FFFFFFFFFFFFFFULL);
}

struct FlatByteTable {
    struct alignas(16) Slot {
        std::uint64_t key = k_vacant_key;
        std::int32_t id = -1;
        std::uint32_t reserved = 0;
    };
    static_assert(sizeof(Slot) == 16);

    std::vector<Slot> slots = std::vector<Slot>(1);
    std::uint64_t mask = 0;

    void reset(std::size_t entry_count) {
        std::size_t cap = 1;
        while (cap < entry_count * 2u) cap <<= 1u;
        slots.assign(cap, Slot{});
        mask = cap - 1u;
    }

    bool insert(std::string_view sv, std::int32_t id, const char* arena_data,
                const std::uint32_t* offsets) noexcept {
        std::uint64_t h = 0;
        const std::uint64_t key = pack_key_and_hash(sv, h);
        const std::size_t len = sv.size();
        std::uint64_t idx = h & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.key == k_vacant_key) {
                s.key = key;
                s.id = id;
                return true;
            }
            if (s.key == key) {
                if (len <= 7u) return false;
                const std::uint32_t start = offsets[static_cast<std::size_t>(s.id)];
                const std::uint32_t end = offsets[static_cast<std::size_t>(s.id) + 1u];
                if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) {
                    return false;
                }
            }
            idx = (idx + 1u) & mask;
        }
    }

    std::int32_t find(std::string_view sv, const char* arena_data,
                      const std::uint32_t* offsets) const noexcept {
        std::uint64_t h = 0;
        const std::uint64_t key = pack_key_and_hash(sv, h);
        const std::size_t len = sv.size();
        std::uint64_t idx = h & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.key == k_vacant_key) return -1;
            if (s.key == key) {
                if (len <= 7u) return s.id;
                const std::uint32_t start = offsets[static_cast<std::size_t>(s.id)];
                const std::uint32_t end = offsets[static_cast<std::size_t>(s.id) + 1u];
                if (end - start == len && std::memcmp(arena_data + start, sv.data(), len) == 0) {
                    return s.id;
                }
            }
            idx = (idx + 1u) & mask;
        }
    }
};

struct AddedTokenBuckets {
    struct Bucket {
        unsigned char first_byte = 0;
        std::size_t min_token_len = 0;
        std::size_t plen = 0;
        std::string lcp;
        std::uint64_t prefix_word = 0;
        std::uint64_t prefix_mask = 0;
        std::array<std::uint32_t, 256> len_offset{};
        std::array<std::uint16_t, 256> len_count{};
        std::vector<std::uint32_t> lengths_pool;
    };

    std::string arena;
    std::vector<std::uint32_t> offsets;
    FlatByteTable table;
    std::array<std::uint16_t, 256> first_byte_to_bucket{};
    std::vector<Bucket> buckets;

    void build(const std::vector<AddedToken>& added_tokens) {
        first_byte_to_bucket.fill(k_empty_bucket);
        buckets.clear();
        arena.clear();
        offsets.assign(added_tokens.size() + 1u, 0u);
        if (added_tokens.empty()) {
            table.reset(0);
            return;
        }
        std::size_t total_bytes = 0;
        for (const AddedToken& t : added_tokens) total_bytes += t.content.size();
        SEPPIA_CHECK(total_bytes <= std::numeric_limits<std::uint32_t>::max(),
                     "added token arena exceeds 4 GiB");
        arena.reserve(total_bytes);
        for (std::size_t i = 0; i < added_tokens.size(); ++i) {
            offsets[i] = static_cast<std::uint32_t>(arena.size());
            arena.append(added_tokens[i].content);
        }
        offsets[added_tokens.size()] = static_cast<std::uint32_t>(arena.size());

        table.reset(added_tokens.size());
        std::array<std::vector<std::size_t>, 256> groups;
        for (std::size_t i = 0; i < added_tokens.size(); ++i) {
            const std::string_view content = added_tokens[i].content;
            (void)table.insert(content, static_cast<std::int32_t>(i), arena.data(), offsets.data());
            groups[static_cast<unsigned char>(content.front())].push_back(i);
        }

        for (std::size_t b0 = 0; b0 < 256u; ++b0) {
            const auto& grp = groups[b0];
            if (grp.empty()) continue;
            first_byte_to_bucket[b0] = static_cast<std::uint16_t>(buckets.size());
            Bucket bucket;
            bucket.first_byte = static_cast<unsigned char>(b0);
            bucket.min_token_len = added_tokens[grp.front()].content.size();
            std::string_view lcp = added_tokens[grp.front()].content;
            for (std::size_t idx : grp) {
                const std::string_view cur = added_tokens[idx].content;
                bucket.min_token_len = std::min(bucket.min_token_len, cur.size());
                std::size_t common = 0;
                const std::size_t lim = std::min(lcp.size(), cur.size());
                while (common < lim && lcp[common] == cur[common]) ++common;
                lcp = lcp.substr(0, common);
            }
            bucket.plen = std::min(lcp.size(), bucket.min_token_len - 1u);
            bucket.lcp.assign(lcp.substr(0, bucket.plen));
            const std::size_t wlen = std::min<std::size_t>(bucket.plen, 8u);
            if (wlen > 0u) {
                std::memcpy(&bucket.prefix_word, bucket.lcp.data(), wlen);
                bucket.prefix_mask =
                    (wlen == 8u) ? ~0ULL : ((1ULL << (wlen * 8u)) - 1ULL);
            }

            std::array<std::vector<std::uint32_t>, 256> by_next;
            for (std::size_t idx : grp) {
                const std::string_view cur = added_tokens[idx].content;
                const auto nb = static_cast<unsigned char>(cur[bucket.plen]);
                by_next[nb].push_back(static_cast<std::uint32_t>(cur.size()));
            }
            for (std::size_t nb = 0; nb < 256u; ++nb) {
                auto& lens = by_next[nb];
                if (lens.empty()) continue;
                std::sort(lens.begin(), lens.end(), std::greater<std::uint32_t>{});
                lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
                bucket.len_offset[nb] = static_cast<std::uint32_t>(bucket.lengths_pool.size());
                bucket.len_count[nb] = static_cast<std::uint16_t>(lens.size());
                bucket.lengths_pool.insert(bucket.lengths_pool.end(), lens.begin(), lens.end());
            }
            buckets.push_back(std::move(bucket));
        }
    }

    std::int32_t lookup_added_index(std::string_view content) const noexcept {
        if (buckets.empty()) return -1;
        return table.find(content, arena.data(), offsets.data());
    }

    std::int32_t match_after_lcp(std::string_view text, std::size_t pos,
                                 const Bucket& b) const noexcept {
        const std::size_t rem = text.size() - pos;
        if (rem < b.min_token_len) return -1;
        const auto nb = static_cast<unsigned char>(text[pos + b.plen]);
        const std::uint16_t count = b.len_count[nb];
        if (count == 0u) return -1;
        const std::uint32_t* lens = b.lengths_pool.data() + b.len_offset[nb];
        for (std::uint16_t k = 0; k < count; ++k) {
            const std::size_t cand_len = lens[k];
            if (cand_len > rem) continue;
            const std::int32_t idx =
                table.find(text.substr(pos, cand_len), arena.data(), offsets.data());
            if (idx >= 0) return idx;
        }
        return -1;
    }

    std::int32_t match_at(std::string_view text, std::size_t pos,
                          std::uint16_t bidx) const noexcept {
        const Bucket& b = buckets[bidx];
        const std::size_t rem = text.size() - pos;
        if (rem < b.min_token_len) return -1;
        if (b.plen > 0u) {
            if (rem >= 8u && b.plen <= 8u) {
                std::uint64_t chunk = 0;
                std::memcpy(&chunk, text.data() + pos, 8u);
                if (((chunk ^ b.prefix_word) & b.prefix_mask) != 0ULL) return -1;
            } else if (std::memcmp(text.data() + pos, b.lcp.data(), b.plen) != 0) {
                return -1;
            }
        }
        return match_after_lcp(text, pos, b);
    }

    bool find_next(std::string_view text, std::size_t pos, std::size_t& match_pos,
                   std::int32_t& added_idx) const noexcept {
        if (buckets.empty() || pos >= text.size()) return false;
        if (buckets.size() == 1u) {
            const Bucket& b = buckets[0];
            if (b.plen >= 2u) {
                while (pos < text.size()) {
                    const std::size_t hit = text.find(b.lcp, pos);
                    if (hit == std::string_view::npos) return false;
                    const std::int32_t idx = match_after_lcp(text, hit, b);
                    if (idx >= 0) {
                        match_pos = hit;
                        added_idx = idx;
                        return true;
                    }
                    pos = hit + 1u;
                }
                return false;
            }
            while (pos < text.size()) {
                const void* found =
                    std::memchr(text.data() + pos, static_cast<int>(b.first_byte), text.size() - pos);
                if (found == nullptr) return false;
                const auto hit = static_cast<std::size_t>(static_cast<const char*>(found) - text.data());
                const std::int32_t idx = match_at(text, hit, 0u);
                if (idx >= 0) {
                    match_pos = hit;
                    added_idx = idx;
                    return true;
                }
                pos = hit + 1u;
            }
            return false;
        }
        if (buckets.size() == 2u) {
            constexpr std::uint64_t k_ones = 0x0101010101010101ULL;
            constexpr std::uint64_t k_highs = 0x8080808080808080ULL;
            const std::uint64_t splat0 = k_ones * static_cast<std::uint64_t>(buckets[0].first_byte);
            const std::uint64_t splat1 = k_ones * static_cast<std::uint64_t>(buckets[1].first_byte);
            const auto has_zero_byte = [](std::uint64_t v) noexcept {
                return (v - k_ones) & ~v & k_highs;
            };
            while (pos + 8u <= text.size()) {
                std::uint64_t w = 0;
                std::memcpy(&w, text.data() + pos, 8u);
                const std::uint64_t mask = has_zero_byte(w ^ splat0) | has_zero_byte(w ^ splat1);
                if (mask == 0ULL) {
                    pos += 8u;
                    continue;
                }
                const std::size_t hit = pos + static_cast<std::size_t>(std::countr_zero(mask) >> 3U);
                const std::uint16_t bidx = first_byte_to_bucket[static_cast<unsigned char>(text[hit])];
                const std::int32_t idx = match_at(text, hit, bidx);
                if (idx >= 0) {
                    match_pos = hit;
                    added_idx = idx;
                    return true;
                }
                pos = hit + 1u;
            }
            for (; pos < text.size(); ++pos) {
                const std::uint16_t bidx = first_byte_to_bucket[static_cast<unsigned char>(text[pos])];
                if (bidx == k_empty_bucket) continue;
                const std::int32_t idx = match_at(text, pos, bidx);
                if (idx >= 0) {
                    match_pos = pos;
                    added_idx = idx;
                    return true;
                }
            }
            return false;
        }
        for (; pos < text.size(); ++pos) {
            const std::uint16_t bidx = first_byte_to_bucket[static_cast<unsigned char>(text[pos])];
            if (bidx == k_empty_bucket) continue;
            const std::int32_t idx = match_at(text, pos, bidx);
            if (idx >= 0) {
                match_pos = pos;
                added_idx = idx;
                return true;
            }
        }
        return false;
    }
};

class BpeMergeTable {
  public:
    struct Entry {
        std::uint64_t key = 0;
        std::int32_t rank = 0;
        std::int32_t result = -1;
    };

    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2u) capacity <<= 1u;
        slots_.assign(capacity, Entry{});
        mask_ = capacity - 1u;
    }

    bool insert(std::uint64_t key, std::int32_t rank, std::int32_t result) {
        std::uint64_t index = math::splitmix64(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) return false;
            index = (index + 1u) & mask_;
        }
        slots_[index] = Entry{key, rank, result};
        return true;
    }

    const Entry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = math::splitmix64(key) & mask_;
        while (true) {
            const Entry& entry = slots_[index];
            if (entry.result < 0) return nullptr;
            if (entry.key == key) return &entry;
            index = (index + 1u) & mask_;
        }
    }

  private:
    std::vector<Entry> slots_ = std::vector<Entry>(1);
    std::uint64_t mask_ = 0;
};

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("tokenizer.json: unsupported ") + what);
}

bool has_type(const Json& v, const char* name) {
    return v.is_object() && v.contains("type") && v["type"] == name;
}

struct PipelineSpec {
    Tokenizer::SplitRule split_rule = Tokenizer::SplitRule::gpt4_o200k;
    bool nfc_normalize = false;
    bool ignore_merges = true;
};

PipelineSpec validate_pipeline(const Json& root, const Json& model) {
    PipelineSpec spec{};
    if (root.contains("normalizer") && !root["normalizer"].is_null()) {
        require(has_type(root["normalizer"], "NFC"), "normalizer (expected none or NFC)");
        spec.nfc_normalize = true;
    }
    const Json& pre = root.at("pre_tokenizer");
    require(has_type(pre, "Sequence") && pre.contains("pretokenizers") && pre["pretokenizers"].is_array(),
            "pre_tokenizer");
    const auto& pts = pre["pretokenizers"];
    Tokenizer::SplitRule rule = Tokenizer::SplitRule::gpt4_o200k;
    std::size_t bytes_idx = 1;
    if (pts.size() == 2u) {
        const Json& split = pts[0];
        require(has_type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        const std::string regex = split["pattern"].value("Regex", std::string{});
        if (regex == k_contraction_split_pattern) {
            rule = Tokenizer::SplitRule::qwen2;
        } else {
            require(regex == k_o200k_split_pattern, "pre_tokenizer.Split");
        }
    } else if (pts.size() == 4u) {
        for (std::size_t i = 0; i < 3u; ++i) {
            const Json& split = pts[i];
            require(has_type(split, "Split") && split.contains("pattern") &&
                        split["pattern"].is_object() &&
                        split.value("behavior", std::string{}) == "Isolated" &&
                        split.value("invert", Json(false)) == false &&
                        split["pattern"].contains("Regex") && split["pattern"]["Regex"].is_string(),
                    "pre_tokenizer.Split");
        }
        const std::string regex0 = pts[0]["pattern"].value("Regex", std::string{});
        require(regex0 == k_cjk_num_stage0_pattern, "pre_tokenizer.Split");
        rule = Tokenizer::SplitRule::cjk_numeric_v1;
        bytes_idx = 3;
    } else {
        require(false, "pre_tokenizer");
    }
    const Json& bytes = pts[bytes_idx];
    require(has_type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                bytes.value("use_regex", Json(true)) == false,
            "pre_tokenizer.ByteLevel");
    require(has_type(root.at("decoder"), "ByteLevel"), "decoder");
    require(has_type(model, "BPE"), "model.type");
    if (model.contains("ignore_merges") && !model["ignore_merges"].is_null()) {
        require(model["ignore_merges"].is_boolean(), "model.ignore_merges");
        spec.ignore_merges = model["ignore_merges"].get<bool>();
    } else {
        spec.ignore_merges = false;
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    require(!model.contains("dropout") || model["dropout"].is_null(), "model.dropout");
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    spec.split_rule = rule;
    return spec;
}

std::array<std::int32_t, 256> byte_to_codepoint() noexcept {
    std::array<std::int32_t, 256> map{};
    std::int32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[static_cast<std::size_t>(b)] = visible ? b : next++;
    }
    return map;
}

std::unordered_map<std::int32_t, char> build_byte_decoder(const std::array<std::int32_t, 256>& b2c) {
    std::unordered_map<std::int32_t, char> decoder;
    decoder.reserve(256);
    for (int b = 0; b < 256; ++b) decoder.emplace(b2c[static_cast<std::size_t>(b)], static_cast<char>(b));
    return decoder;
}

bool try_byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder,
                             std::string& out) {
    out.clear();
    out.reserve(token.size());
    for (std::size_t off = 0; off < token.size();) {
        const uni::CodepointSpan cp = uni::utf8_codepoint_at(token, off, "tokenizer vocabulary");
        const auto it = decoder.find(cp.value);
        if (it == decoder.end()) return false;
        out.push_back(it->second);
        off += cp.length;
    }
    return true;
}

std::string byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder) {
    std::string bytes;
    if (!try_byte_level_to_bytes(token, decoder, bytes)) {
        throw std::invalid_argument("tokenizer vocabulary token outside the byte-level alphabet");
    }
    return bytes;
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) | static_cast<std::uint32_t>(right);
}

enum : std::uint16_t {
    k_lu = 1,
    k_ll = 2,
    k_lt = 4,
    k_lm = 8,
    k_lo = 16,
    k_m = 32,
    k_n = 64,
    k_space = 128,
    k_crlf = 256,
    k_blank = 512,
    k_slash = 1024,
    k_punct_sym = 2048,
    k_ascii_punct = 4096,
    k_ascii_alpha = 8192,
    k_cjk_kana = 16384,
};
constexpr std::uint16_t k_letter = k_lu | k_ll | k_lt | k_lm | k_lo;

bool is_cjk_or_kana(std::int32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FF);
}

bool is_ascii_punct(std::int32_t cp) noexcept {
    return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
           (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
}

std::uint16_t classify(std::int32_t cp) noexcept {
    std::uint16_t m = 0;
    switch (utf8proc_category(cp)) {
        case UTF8PROC_CATEGORY_LU: m |= k_lu; break;
        case UTF8PROC_CATEGORY_LL: m |= k_ll; break;
        case UTF8PROC_CATEGORY_LT: m |= k_lt; break;
        case UTF8PROC_CATEGORY_LM: m |= k_lm; break;
        case UTF8PROC_CATEGORY_LO: m |= k_lo; break;
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_MC:
        case UTF8PROC_CATEGORY_ME: m |= k_m; break;
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO: m |= k_n; break;
        case UTF8PROC_CATEGORY_PC:
        case UTF8PROC_CATEGORY_PD:
        case UTF8PROC_CATEGORY_PS:
        case UTF8PROC_CATEGORY_PE:
        case UTF8PROC_CATEGORY_PI:
        case UTF8PROC_CATEGORY_PF:
        case UTF8PROC_CATEGORY_PO:
        case UTF8PROC_CATEGORY_SM:
        case UTF8PROC_CATEGORY_SC:
        case UTF8PROC_CATEGORY_SK:
        case UTF8PROC_CATEGORY_SO: m |= k_punct_sym; break;
        default: break;
    }
    if (uni::is_regex_space(cp)) m |= k_space;
    if (cp == '\r' || cp == '\n') m |= k_crlf;
    if (cp == ' ') m |= k_blank;
    if (cp == '/') m |= k_slash;
    if (is_ascii_punct(cp)) m |= k_ascii_punct;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) m |= k_ascii_alpha;
    if (is_cjk_or_kana(cp)) m |= k_cjk_kana;
    return m;
}

using ClassPred = bool (*)(std::uint16_t) noexcept;
bool c_prefix(std::uint16_t m) noexcept { return !(m & (k_crlf | k_letter | k_n)); }
bool c_upper(std::uint16_t m) noexcept { return (m & (k_lu | k_lt | k_lm | k_lo | k_m)) != 0; }
bool c_lower(std::uint16_t m) noexcept { return (m & (k_ll | k_lm | k_lo | k_m)) != 0; }
bool c_letter_mark(std::uint16_t m) noexcept { return (m & (k_letter | k_m)) != 0; }
bool c_number(std::uint16_t m) noexcept { return (m & k_n) != 0; }
bool c_blank(std::uint16_t m) noexcept { return (m & k_blank) != 0; }
bool c_symbol(std::uint16_t m) noexcept { return !(m & (k_space | k_letter | k_n)); }
bool c_symbol_no_mark(std::uint16_t m) noexcept { return !(m & (k_space | k_letter | k_m | k_n)); }
bool c_crlf_slash(std::uint16_t m) noexcept { return (m & (k_crlf | k_slash)) != 0; }
bool c_crlf(std::uint16_t m) noexcept { return (m & k_crlf) != 0; }
bool c_space(std::uint16_t m) noexcept { return (m & k_space) != 0; }
bool c_punct_sym(std::uint16_t m) noexcept { return (m & k_punct_sym) != 0; }
bool c_ascii_punct(std::uint16_t m) noexcept { return (m & k_ascii_punct) != 0; }
bool c_ascii_alpha(std::uint16_t m) noexcept { return (m & k_ascii_alpha) != 0; }
bool c_cjk_kana(std::uint16_t m) noexcept { return (m & k_cjk_kana) != 0; }
bool c_non_crlf_l_p_s(std::uint16_t m) noexcept { return !(m & (k_crlf | k_letter | k_punct_sym)); }

struct Element {
    ClassPred pred;
    std::size_t min;
    std::size_t max;
};
constexpr std::size_t k_many = std::numeric_limits<std::size_t>::max();

struct TextView {
    const std::vector<std::int32_t>& cps;
    const std::vector<std::uint16_t>& cls;
};

bool match_elements(const TextView& t, std::span<const Element> elems, std::size_t pos, bool not_followed_by_nonspace,
                    std::size_t& end) noexcept {
    if (elems.empty()) {
        if (not_followed_by_nonspace && pos < t.cls.size() && !c_space(t.cls[pos])) return false;
        end = pos;
        return true;
    }
    const Element& e = elems.front();
    std::size_t n = 0;
    while (n < e.max && pos + n < t.cls.size() && e.pred(t.cls[pos + n])) ++n;
    if (n < e.min) return false;
    for (std::size_t k = n + 1; k-- > e.min;) {
        if (match_elements(t, elems.subspan(1), pos + k, not_followed_by_nonspace, end)) return true;
    }
    return false;
}

std::size_t contraction(const TextView& t, std::size_t pos) noexcept {
    const auto& c = t.cps;
    if (pos >= c.size() || c[pos] != '\'') return pos;
    const auto is = [&](std::size_t i, char lower) noexcept {
        if (i >= c.size()) return false;
        const std::int32_t v = c[i];
        if (v == lower || v == lower - 32) return true;
        return lower == 's' && v == 0x17F;
    };
    if (is(pos + 1, 's') || is(pos + 1, 't') || is(pos + 1, 'm') || is(pos + 1, 'd')) return pos + 2;
    if (is(pos + 1, 'r') && is(pos + 2, 'e')) return pos + 3;
    if (is(pos + 1, 'v') && is(pos + 2, 'e')) return pos + 3;
    if (is(pos + 1, 'l') && is(pos + 2, 'l')) return pos + 3;
    return pos;
}

bool match_elements_bounded(const TextView& t, std::span<const Element> elems, std::size_t pos,
                            std::size_t limit, bool not_followed_by_nonspace,
                            std::size_t& end) noexcept {
    if (elems.empty()) {
        if (not_followed_by_nonspace && pos < limit && !c_space(t.cls[pos])) return false;
        end = pos;
        return true;
    }
    const Element& e = elems.front();
    std::size_t n = 0;
    while (n < e.max && pos + n < limit && e.pred(t.cls[pos + n])) ++n;
    if (n < e.min) return false;
    for (std::size_t k = n + 1; k-- > e.min;) {
        if (match_elements_bounded(t, elems.subspan(1), pos + k, limit, not_followed_by_nonspace,
                                   end)) {
            return true;
        }
    }
    return false;
}

std::size_t cjk_stage3_end(const TextView& t, std::size_t pos, std::size_t limit) noexcept {
    static constexpr Element k_p1[] = {{c_ascii_punct, 1, 1}, {c_ascii_alpha, 1, k_many}};
    static constexpr Element k_p2[] = {{c_non_crlf_l_p_s, 0, 1}, {c_letter_mark, 1, k_many}};
    static constexpr Element k_p3[] = {{c_blank, 0, 1}, {c_punct_sym, 1, k_many}, {c_crlf, 0, k_many}};
    static constexpr Element k_p4[] = {{c_space, 0, k_many}, {c_crlf, 1, k_many}};
    static constexpr Element k_p5[] = {{c_space, 1, k_many}};
    std::size_t end = pos;
    if (match_elements_bounded(t, k_p1, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p2, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p3, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p4, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p5, pos, limit, true, end)) return end;
    if (match_elements_bounded(t, k_p5, pos, limit, false, end)) return end;
    return pos + 1;
}

std::size_t piece_end(const TextView& t, std::size_t pos, Tokenizer::SplitRule rule) noexcept {
    static constexpr Element k_a5[] = {{c_space, 0, k_many}, {c_crlf, 1, k_many}};
    static constexpr Element k_a6[] = {{c_space, 1, k_many}};
    std::size_t end = pos;
    if (rule == Tokenizer::SplitRule::qwen2) {
        static constexpr Element k_q1[] = {{c_prefix, 0, 1}, {c_letter_mark, 1, k_many}};
        static constexpr Element k_q2[] = {{c_number, 1, 1}};
        static constexpr Element k_q3[] = {{c_blank, 0, 1}, {c_symbol_no_mark, 1, k_many}, {c_crlf, 0, k_many}};
        const std::size_t c_end = contraction(t, pos);
        if (c_end > pos) return c_end;
        if (match_elements(t, k_q1, pos, false, end)) return end;
        if (match_elements(t, k_q2, pos, false, end)) return end;
        if (match_elements(t, k_q3, pos, false, end)) return end;
    } else if (rule == Tokenizer::SplitRule::tekken_v15) {
        static constexpr Element k_t1[] = {{c_prefix, 0, 1}, {c_upper, 0, k_many}, {c_lower, 1, k_many}};
        static constexpr Element k_t2[] = {{c_prefix, 0, 1}, {c_upper, 1, k_many}, {c_lower, 0, k_many}};
        static constexpr Element k_t4[] = {{c_blank, 0, 1}, {c_symbol, 1, k_many}, {c_crlf_slash, 0, k_many}};
        if (match_elements(t, k_t1, pos, false, end)) return end;
        if (match_elements(t, k_t2, pos, false, end)) return end;
        if (c_number(t.cls[pos])) {
            std::size_t run = pos + 1;
            while (run < t.cls.size() && c_number(t.cls[run])) ++run;
            const std::size_t rem = (run - pos) % 3u;
            return pos + (rem == 0u ? 3u : rem);
        }
        if (match_elements(t, k_t4, pos, false, end)) return end;
    } else {
        static constexpr Element k_a1[] = {{c_prefix, 0, 1}, {c_upper, 0, k_many}, {c_lower, 1, k_many}};
        static constexpr Element k_a2[] = {{c_prefix, 0, 1}, {c_upper, 1, k_many}, {c_lower, 0, k_many}};
        static constexpr Element k_a3[] = {{c_number, 1, 3}};
        static constexpr Element k_a4[] = {{c_blank, 0, 1}, {c_symbol, 1, k_many}, {c_crlf_slash, 0, k_many}};
        if (match_elements(t, k_a1, pos, false, end)) return contraction(t, end);
        if (match_elements(t, k_a2, pos, false, end)) return contraction(t, end);
        if (match_elements(t, k_a3, pos, false, end)) return end;
        if (match_elements(t, k_a4, pos, false, end)) return end;
    }
    if (match_elements(t, k_a5, pos, false, end)) return end;
    if (match_elements(t, k_a6, pos, true, end)) return end;
    if (match_elements(t, k_a6, pos, false, end)) return end;
    return pos + 1;
}

struct BpeNode {
    std::int32_t symbol = -1;
    std::int32_t previous = -1;
    std::int32_t next = -1;
    std::uint32_t generation = 0;
    bool live = true;
};

struct BpeCandidate {
    std::int32_t rank = 0;
    std::int32_t left = -1;
    std::int32_t right = -1;
    std::int32_t result = -1;
    std::uint32_t left_generation = 0;
    std::uint32_t right_generation = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) return lhs.rank > rhs.rank;
        return lhs.left > rhs.left;
    }
};

std::optional<std::int32_t> read_gguf_token_id(const gguf::File& file, std::string_view key, std::size_t vocab_size) {
    if (const auto u = file.kv_u64(key)) {
        if (*u >= vocab_size) throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        return static_cast<std::int32_t>(*u);
    }
    if (const auto i = file.kv_i64(key)) {
        if (*i < 0 || static_cast<std::size_t>(*i) >= vocab_size) {
            throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        }
        return static_cast<std::int32_t>(*i);
    }
    return std::nullopt;
}

std::vector<std::int32_t> read_gguf_token_types(const gguf::File& file, std::size_t expected_count) {
    if (const auto* i32 = file.kv_i32_array("tokenizer.ggml.token_type")) {
        if (i32->size() != expected_count) {
            throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
        }
        return *i32;
    }
    if (const auto* arr = file.kv_array("tokenizer.ggml.token_type")) {
        if (const auto* u32 = std::get_if<std::vector<std::uint32_t>>(&arr->data)) {
            if (u32->size() != expected_count) {
                throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
            }
            std::vector<std::int32_t> out(u32->size());
            for (std::size_t i = 0; i < u32->size(); ++i) out[i] = static_cast<std::int32_t>((*u32)[i]);
            return out;
        }
        throw std::invalid_argument("gguf: tokenizer.ggml.token_type must be an integer array");
    }
    return {};
}

void insert_merge_pair(BpeMergeTable& merges, const StringIdMap& by_symbol, std::string_view left,
                       std::string_view right, std::string& merged, std::int32_t rank,
                       const char* prefix) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto l = by_symbol.find(left);
    const auto r = by_symbol.find(right);
    const auto m = by_symbol.find(std::string_view(merged));
    if (l == by_symbol.end() || r == by_symbol.end() || m == by_symbol.end()) {
        throw std::invalid_argument(std::string(prefix) + "merge references a symbol outside the vocabulary");
    }
    if (!merges.insert(pair_key(l->second, r->second), rank, m->second)) {
        throw std::invalid_argument(std::string(prefix) + "duplicate merge");
    }
}

void populate_byte_ids(std::array<std::int32_t, 256>& byte_ids, const StringIdMap& by_symbol,
                       const std::array<std::int32_t, 256>& b2c, const char* prefix) {
    for (int b = 0; b < 256; ++b) {
        const std::string sym = uni::codepoint_to_utf8(b2c[static_cast<std::size_t>(b)]);
        const auto it = by_symbol.find(std::string_view(sym));
        if (it == by_symbol.end()) throw std::invalid_argument(std::string(prefix) + "byte token missing");
        byte_ids[static_cast<std::size_t>(b)] = it->second;
    }
}

std::int32_t parse_nonneg_id(std::string_view src, const char* err) {
    if (src.empty()) throw std::invalid_argument(err);
    std::int64_t v = 0;
    for (char ch : src) {
        if (ch < '0' || ch > '9') throw std::invalid_argument(err);
        v = v * 10 + (ch - '0');
        if (v > k_max_tiktoken_id) throw std::invalid_argument(err);
    }
    return static_cast<std::int32_t>(v);
}

std::string decode_base64_bytes(std::string_view src) {
    if (src.empty() || (src.size() & 3u) == 1u) {
        throw std::invalid_argument("tiktoken.model: invalid base64 token");
    }
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    out.reserve((src.size() * 3u) / 4u);
    std::uint32_t buf = 0;
    int bits = 0;
    int pad_count = 0;
    for (unsigned char ch : src) {
        if (ch == '=') {
            if (++pad_count > 2) throw std::invalid_argument("tiktoken.model: invalid base64 token");
            continue;
        }
        const int v = val(ch);
        if (v < 0 || pad_count > 0) throw std::invalid_argument("tiktoken.model: invalid base64 token");
        buf = (buf << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFFu));
        }
    }
    if (out.empty()) throw std::invalid_argument("tiktoken.model: empty base64 token");
    return out;
}

std::string extract_config_token(const Json& cfg, const char* key) {
    if (!cfg.is_object() || !cfg.contains(key)) return {};
    const Json& v = cfg[key];
    if (v.is_string()) return v.get<std::string>();
    if (v.is_object() && v.contains("content") && v["content"].is_string()) {
        return v["content"].get<std::string>();
    }
    return {};
}

bool is_all_ascii(std::string_view s) noexcept {
    std::size_t off = 0;
    while (off + 8u <= s.size()) {
        std::uint64_t w = 0;
        std::memcpy(&w, s.data() + off, 8u);
        if ((w & 0x8080808080808080ULL) != 0ULL) return false;
        off += 8u;
    }
    for (; off < s.size(); ++off) {
        if (static_cast<unsigned char>(s[off]) >= 0x80u) return false;
    }
    return true;
}

}  // namespace

struct Tokenizer::Impl {
    std::string vocab_arena;
    std::vector<std::uint32_t> token_offsets;
    std::size_t vocab_count = 0;
    std::vector<bool> special;
    std::vector<bool> added;
    FlatByteTable vocab_table;
    BpeMergeTable merges;
    std::array<std::int32_t, 256> byte_ids{};
    std::size_t max_added_bytes = 0;
    std::vector<AddedToken> added_tokens;
    AddedTokenBuckets added_buckets;
    std::optional<std::int32_t> bos_id;
    std::optional<std::int32_t> eos_id;
    SplitRule split_rule = SplitRule::gpt4_o200k;
    std::string pre_tokenizer;
    bool rank_bpe = false;
    bool nfc_normalize = false;
    bool ignore_merges = true;

    std::string_view token_view(std::int32_t id) const noexcept {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_count) return {};
        const auto idx = static_cast<std::size_t>(id);
        const std::uint32_t start = token_offsets[idx];
        const std::uint32_t end = token_offsets[idx + 1u];
        return std::string_view(vocab_arena.data() + start, end - start);
    }

    std::int32_t find_vocab(std::string_view sv) const noexcept {
        return vocab_table.find(sv, vocab_arena.data(), token_offsets.data());
    }

    void build_vocab_storage(const std::vector<std::string>& raw_tokens,
                             const std::vector<bool>& in_vocab, bool reject_dup,
                             const char* dup_err) {
        vocab_count = raw_tokens.size();
        std::size_t total_bytes = 0;
        std::size_t vocab_entries = 0;
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            total_bytes += raw_tokens[i].size();
            if (in_vocab[i]) ++vocab_entries;
        }
        SEPPIA_CHECK(total_bytes <= std::numeric_limits<std::uint32_t>::max(),
                     "tokenizer vocab arena exceeds 4 GiB");
        vocab_arena.clear();
        vocab_arena.reserve(total_bytes + 8u);
        token_offsets.resize(raw_tokens.size() + 1u);
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            token_offsets[i] = static_cast<std::uint32_t>(vocab_arena.size());
            vocab_arena.append(raw_tokens[i]);
        }
        token_offsets[raw_tokens.size()] = static_cast<std::uint32_t>(vocab_arena.size());
        vocab_arena.append(8u, '\0');

        vocab_table.reset(vocab_entries);
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            if (!in_vocab[i]) continue;
            const std::uint32_t start = token_offsets[i];
            const std::uint32_t end = token_offsets[i + 1u];
            const std::string_view sv(vocab_arena.data() + start, end - start);
            if (!vocab_table.insert(sv, static_cast<std::int32_t>(i), vocab_arena.data(),
                                    token_offsets.data()) &&
                reject_dup) {
                throw std::invalid_argument(dup_err);
            }
        }
    }

    void encode_piece(std::string_view piece, std::vector<std::int32_t>& ids) const {
        if (ignore_merges || piece.size() == 1u) {
            const std::int32_t found = find_vocab(piece);
            if (found >= 0) {
                ids.push_back(found);
                return;
            }
        }
        std::vector<BpeNode> nodes(piece.size());
        for (std::size_t i = 0; i < piece.size(); ++i) {
            nodes[i] = BpeNode{.symbol = byte_ids[static_cast<unsigned char>(piece[i])],
                               .previous = static_cast<std::int32_t>(i) - 1,
                               .next = i + 1 == piece.size() ? -1 : static_cast<std::int32_t>(i + 1)};
        }
        std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> queue;
        std::string merged;
        const auto push_candidate = [&](std::int32_t left) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) return;
            const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) return;
            const std::int32_t ls = nodes[static_cast<std::size_t>(left)].symbol;
            const std::int32_t rs = nodes[static_cast<std::size_t>(right)].symbol;
            std::int32_t rank = -1;
            std::int32_t result = -1;
            if (rank_bpe) {
                const std::string_view lb = token_view(ls);
                const std::string_view rb = token_view(rs);
                merged.clear();
                merged.reserve(lb.size() + rb.size());
                merged.append(lb);
                merged.append(rb);
                const std::int32_t id = find_vocab(merged);
                if (id < 0) return;
                rank = id;
                result = id;
            } else {
                const auto* rule = merges.find(pair_key(ls, rs));
                if (rule == nullptr) return;
                rank = rule->rank;
                result = rule->result;
            }
            queue.push(BpeCandidate{rank, left, right, result,
                                    nodes[static_cast<std::size_t>(left)].generation,
                                    nodes[static_cast<std::size_t>(right)].generation});
        };
        for (std::size_t i = 0; i + 1 < nodes.size(); ++i) push_candidate(static_cast<std::int32_t>(i));
        while (!queue.empty()) {
            const BpeCandidate c = queue.top();
            queue.pop();
            BpeNode& left = nodes[static_cast<std::size_t>(c.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(c.right)];
            if (!left.live || !right.live || left.next != c.right || left.generation != c.left_generation ||
                right.generation != c.right_generation) {
                continue;
            }
            left.symbol = c.result;
            ++left.generation;
            left.next = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].previous = c.left;
            push_candidate(left.previous);
            push_candidate(c.left);
        }
        for (std::int32_t n = nodes.empty() ? -1 : 0; n >= 0; n = nodes[static_cast<std::size_t>(n)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(n)].symbol);
        }
    }

    void encode_ordinary(std::string_view text, std::vector<std::int32_t>& ids) const {
        if (text.empty()) return;
        if (split_rule == SplitRule::tekken_v15 && !uni::is_valid_utf8(text)) {
            std::size_t off = 0;
            while (off < text.size()) {
                std::size_t valid_end = off;
                while (valid_end < text.size()) {
                    utf8proc_int32_t cp = 0;
                    const utf8proc_ssize_t len = utf8proc_iterate(
                        reinterpret_cast<const utf8proc_uint8_t*>(text.data() + valid_end),
                        static_cast<utf8proc_ssize_t>(text.size() - valid_end), &cp);
                    if (len <= 0) break;
                    valid_end += static_cast<std::size_t>(len);
                }
                if (valid_end > off) {
                    encode_ordinary(text.substr(off, valid_end - off), ids);
                    off = valid_end;
                } else {
                    ids.push_back(byte_ids[static_cast<unsigned char>(text[off])]);
                    ++off;
                }
            }
            return;
        }
        std::string normalized;
        if (nfc_normalize && !is_all_ascii(text)) {
            normalized = uni::normalize_nfc(text);
            text = normalized;
        }
        const auto spans = uni::utf8_codepoints(text, "Tokenizer::encode input");
        std::vector<std::int32_t> cps(spans.size());
        std::vector<std::uint16_t> cls(spans.size());
        for (std::size_t i = 0; i < spans.size(); ++i) {
            cps[i] = spans[i].value;
            cls[i] = classify(spans[i].value);
        }
        const TextView t{cps, cls};
        auto emit_span = [&](std::size_t p_begin, std::size_t p_end) {
            if (p_begin >= p_end) return;
            const std::size_t b = spans[p_begin].offset;
            const std::size_t e = p_end < spans.size() ? spans[p_end].offset : text.size();
            encode_piece(text.substr(b, e - b), ids);
        };
        if (split_rule == SplitRule::cjk_numeric_v1) {
            auto run_stage2_3 = [&](std::size_t seg_begin, std::size_t seg_end) {
                std::size_t cur = seg_begin;
                while (cur < seg_end) {
                    if (c_cjk_kana(cls[cur])) {
                        std::size_t end = cur + 1;
                        while (end < seg_end && c_cjk_kana(cls[end])) ++end;
                        emit_span(cur, end);
                        cur = end;
                        continue;
                    }
                    std::size_t gap_end = cur + 1;
                    while (gap_end < seg_end && !c_cjk_kana(cls[gap_end])) ++gap_end;
                    for (std::size_t p = cur; p < gap_end;) {
                        const std::size_t next = cjk_stage3_end(t, p, gap_end);
                        emit_span(p, next);
                        p = next;
                    }
                    cur = gap_end;
                }
            };
            std::size_t pos = 0;
            while (pos < cps.size()) {
                if (c_number(cls[pos])) {
                    std::size_t end = pos + 1;
                    while (end < cps.size() && end - pos < 3u && c_number(cls[end])) ++end;
                    emit_span(pos, end);
                    pos = end;
                    continue;
                }
                std::size_t gap_end = pos + 1;
                while (gap_end < cps.size() && !c_number(cls[gap_end])) ++gap_end;
                run_stage2_3(pos, gap_end);
                pos = gap_end;
            }
            return;
        }
        for (std::size_t pos = 0; pos < cps.size();) {
            const std::size_t end = piece_end(t, pos, split_rule);
            emit_span(pos, end);
            pos = end;
        }
    }
};

Tokenizer::Tokenizer(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::load(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (auto pg = checkpoint::open_primary_gguf(resolved)) {
        return from_gguf(*pg);
    }
    if (const auto tok_json = checkpoint::read_optional_meta_text(resolved, "tokenizer.json")) {
        return from_json(*tok_json);
    }
    if (const auto tekken = checkpoint::read_optional_meta_text(resolved, "tekken.json")) {
        return from_tekken(*tekken);
    }
    if (const auto tiktoken = checkpoint::read_optional_meta_text(resolved, "tiktoken.model")) {
        const std::string cfg =
            checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json").value_or("");
        return from_tiktoken(*tiktoken, cfg);
    }
    const std::filesystem::path dir =
        std::filesystem::is_directory(resolved) ? resolved : resolved.parent_path();
    return from_json(os::read_text(dir / "tokenizer.json"));
}

Tokenizer Tokenizer::from_tekken(std::string_view tekken_json) {
    const Json root = Json::parse(tekken_json);
    if (!root.is_object() || !root.contains("config") || !root["config"].is_object() ||
        !root.contains("vocab") || !root["vocab"].is_array()) {
        throw std::invalid_argument("tekken.json: missing config or vocab");
    }
    const Json& cfg = root["config"];
    const std::int32_t num_special = cfg.value("default_num_special_tokens", 1000);
    if (num_special < 0 || num_special > k_max_tiktoken_id) {
        throw std::invalid_argument("tekken.json: invalid default_num_special_tokens");
    }
    const Json& vocab = root["vocab"];
    if (vocab.empty()) throw std::invalid_argument("tekken.json: empty vocab");

    std::int32_t max_id = num_special - 1;
    if (cfg.contains("num_vocab_tokens") && cfg["num_vocab_tokens"].is_number_integer()) {
        const auto nvt = cfg["num_vocab_tokens"].get<std::int64_t>();
        if (nvt <= 0 || nvt > k_max_tiktoken_id) {
            throw std::invalid_argument("tekken.json: invalid num_vocab_tokens");
        }
        max_id = std::max(max_id, static_cast<std::int32_t>(nvt - 1));
    }

    std::vector<std::pair<std::int32_t, std::string>> vocab_entries;
    vocab_entries.reserve(vocab.size());
    for (const Json& item : vocab) {
        if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
            !item.contains("token_bytes") || !item["token_bytes"].is_string()) {
            throw std::invalid_argument("tekken.json: malformed vocab entry");
        }
        const auto rank = item["rank"].get<std::int64_t>();
        if (rank < 0 || rank > k_max_tiktoken_id - num_special) {
            throw std::invalid_argument("tekken.json: invalid vocab rank");
        }
        const auto id = static_cast<std::int32_t>(rank + num_special);
        std::string bytes = decode_base64_bytes(item["token_bytes"].get_ref<const std::string&>());
        max_id = std::max(max_id, id);
        vocab_entries.emplace_back(id, std::move(bytes));
    }

    std::vector<AddedToken> parsed_specials;
    if (root.contains("special_tokens")) {
        if (!root["special_tokens"].is_array()) {
            throw std::invalid_argument("tekken.json: special_tokens must be an array");
        }
        for (const Json& item : root["special_tokens"]) {
            if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
                !item.contains("token_str") || !item["token_str"].is_string()) {
                throw std::invalid_argument("tekken.json: malformed special_tokens entry");
            }
            const auto rank = item["rank"].get<std::int64_t>();
            if (rank < 0 || rank >= num_special) {
                throw std::invalid_argument("tekken.json: special token rank out of range");
            }
            AddedToken t;
            t.id = static_cast<std::int32_t>(rank);
            t.content = item["token_str"].get<std::string>();
            t.special = item.value("is_control", true);
            if (t.content.empty()) continue;
            parsed_specials.push_back(std::move(t));
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    auto impl = std::make_shared<Impl>();
    impl->rank_bpe = true;
    impl->split_rule = SplitRule::tekken_v15;
    impl->pre_tokenizer = "tekken";
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    for (std::int32_t id = 0; id < num_special && static_cast<std::size_t>(id) < size; ++id) {
        impl->special[static_cast<std::size_t>(id)] = true;
    }

    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    std::array<bool, 256> seen_byte{};

    for (auto& [id, bytes] : vocab_entries) {
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate vocab rank");
        present[idx] = true;
        in_vocab[idx] = true;
        if (bytes.size() == 1u) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            impl->byte_ids[b] = id;
            seen_byte[b] = true;
        }
        raw_tokens[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tekken.json: byte token missing");
        }
    }

    for (AddedToken& t : parsed_specials) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate special token rank");
        present[idx] = true;
        raw_tokens[idx] = t.content;
        impl->special[idx] = t.special;
        impl->added[idx] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, true, "tekken.json: duplicate vocab bytes");
    impl->added_buckets.build(impl->added_tokens);

    if (const std::int32_t idx = impl->added_buckets.lookup_added_index("<s>"); idx >= 0) {
        impl->bos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
    }
    if (const std::int32_t idx = impl->added_buckets.lookup_added_index("</s>"); idx >= 0) {
        impl->eos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
    }
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_tiktoken(std::string_view tiktoken_model,
                                   std::string_view tokenizer_config_json) {
    auto impl = std::make_shared<Impl>();
    impl->rank_bpe = true;
    impl->split_rule = SplitRule::qwen2;

    std::vector<std::pair<std::int32_t, std::string>> base_entries;
    base_entries.reserve(std::min<std::size_t>(tiktoken_model.size() / 6u + 1u, 262144u));
    std::int32_t max_id = -1;
    for (std::size_t pos = 0; pos < tiktoken_model.size();) {
        std::size_t end = tiktoken_model.find('\n', pos);
        if (end == std::string_view::npos) end = tiktoken_model.size();
        std::string_view line = tiktoken_model.substr(pos, end - pos);
        pos = (end < tiktoken_model.size()) ? end + 1 : end;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const std::size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) {
            throw std::invalid_argument("tiktoken.model: malformed line");
        }
        const std::int32_t rank = parse_nonneg_id(line.substr(sp + 1), "tiktoken.model: invalid rank");
        base_entries.emplace_back(rank, decode_base64_bytes(line.substr(0, sp)));
        max_id = std::max(max_id, rank);
    }
    if (base_entries.empty()) throw std::invalid_argument("tiktoken.model: empty vocabulary");

    Json cfg;
    std::vector<AddedToken> parsed_added;
    if (!tokenizer_config_json.empty()) {
        cfg = Json::parse(tokenizer_config_json);
        if (cfg.is_object()) {
            if (cfg.contains("pretokenize_regex") && cfg["pretokenize_regex"].is_string()) {
                const std::string& regex = cfg["pretokenize_regex"].get_ref<const std::string&>();
                if (regex == k_o200k_split_pattern) {
                    impl->split_rule = SplitRule::gpt4_o200k;
                } else if (regex == k_contraction_split_pattern) {
                    impl->split_rule = SplitRule::qwen2;
                }
            }
            if (cfg.contains("added_tokens_decoder") && cfg["added_tokens_decoder"].is_object()) {
                for (const auto& item : cfg["added_tokens_decoder"].items()) {
                    const Json& a = item.value();
                    AddedToken t;
                    t.id = parse_nonneg_id(item.key(), "tokenizer_config.json: invalid added token id");
                    t.content = a.at("content").get<std::string>();
                    t.special = a.contains("special") && a["special"].is_boolean() &&
                                a["special"].get<bool>();
                    if (t.content.empty()) continue;
                    max_id = std::max(max_id, t.id);
                    parsed_added.push_back(std::move(t));
                }
            }
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    std::array<bool, 256> seen_byte{};

    for (auto& [rank, bytes] : base_entries) {
        const auto idx = static_cast<std::size_t>(rank);
        if (present[idx]) throw std::invalid_argument("tiktoken.model: duplicate rank");
        present[idx] = true;
        in_vocab[idx] = true;
        if (bytes.size() == 1u) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            impl->byte_ids[b] = rank;
            seen_byte[b] = true;
        }
        raw_tokens[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tiktoken.model: byte token missing");
        }
    }

    for (AddedToken& t : parsed_added) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) throw std::invalid_argument("tokenizer_config.json: added token overlaps vocabulary");
        present[idx] = true;
        raw_tokens[idx] = t.content;
        impl->special[idx] = t.special;
        impl->added[idx] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, true, "tiktoken.model: duplicate token bytes");
    impl->added_buckets.build(impl->added_tokens);

    if (cfg.is_object()) {
        if (const std::string bos = extract_config_token(cfg, "bos_token"); !bos.empty()) {
            const std::int32_t idx = impl->added_buckets.lookup_added_index(bos);
            if (idx >= 0) impl->bos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
        }
        if (const std::string eos = extract_config_token(cfg, "eos_token"); !eos.empty()) {
            const std::int32_t idx = impl->added_buckets.lookup_added_index(eos);
            if (idx >= 0) impl->eos_id = impl->added_tokens[static_cast<std::size_t>(idx)].id;
        }
    }
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_json(std::string_view tokenizer_json) {
    const Json root = Json::parse(tokenizer_json);
    const Json& model = root.at("model");
    const PipelineSpec spec = validate_pipeline(root, model);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    auto impl = std::make_shared<Impl>();
    impl->split_rule = spec.split_rule;
    impl->nfc_normalize = spec.nfc_normalize;
    impl->ignore_merges = spec.ignore_merges;
    const Json& vocab = model.at("vocab");
    StringIdMap by_symbol;
    by_symbol.reserve(vocab.size());
    std::int32_t max_id = -1;
    for (const auto& item : vocab.items()) {
        const auto id = item.value().get<std::int32_t>();
        if (id < 0) throw std::invalid_argument("tokenizer.json: negative vocabulary id");
        if (!by_symbol.emplace(item.key(), id).second) throw std::invalid_argument("tokenizer.json: duplicate token");
        max_id = std::max(max_id, id);
    }
    for (const Json& a : root.at("added_tokens")) max_id = std::max(max_id, a.at("id").get<std::int32_t>());
    const auto size = static_cast<std::size_t>(max_id + 1);
    impl->special.assign(size, false);
    impl->added.assign(size, false);
    std::vector<std::string> raw_tokens(size);
    std::vector<bool> present(size, false);
    std::vector<bool> in_vocab(size, false);
    for (const auto& [symbol, id] : by_symbol) {
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("tokenizer.json: duplicate vocabulary id");
        present[idx] = true;
        in_vocab[idx] = true;
        raw_tokens[idx] = byte_level_to_bytes(symbol, byte_decoder);
    }

    for (const Json& a : root.at("added_tokens")) {
        AddedToken t;
        t.id = a.at("id").get<std::int32_t>();
        t.content = a.at("content").get<std::string>();
        t.special = a.at("special").get<bool>();
        if (t.content.empty() || a.value("single_word", false) || a.value("lstrip", false) ||
            a.value("rstrip", false) || a.value("normalized", false)) {
            throw std::invalid_argument("tokenizer.json: unsupported added token " + t.content);
        }
        const auto index = static_cast<std::size_t>(t.id);
        if (present[index]) throw std::invalid_argument("tokenizer.json: added token overlaps the vocabulary");
        present[index] = true;
        raw_tokens[index] = t.content;
        impl->special[index] = t.special;
        impl->added[index] = true;
        impl->max_added_bytes = std::max(impl->max_added_bytes, t.content.size());
        impl->added_tokens.push_back(std::move(t));
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, false, "");
    impl->added_buckets.build(impl->added_tokens);

    const Json& merges = model.at("merges");
    impl->merges.reset(merges.size());
    std::string merged;
    std::int32_t rank = 0;
    for (const Json& item : merges) {
        std::string_view left;
        std::string_view right;
        if (item.is_array() && item.size() == 2u) {
            left = item[0].get_ref<const std::string&>();
            right = item[1].get_ref<const std::string&>();
        } else {
            const std::string_view pair = item.get_ref<const std::string&>();
            const std::size_t space = pair.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("tokenizer.json: malformed merge");
            left = pair.substr(0, space);
            right = pair.substr(space + 1);
        }
        insert_merge_pair(impl->merges, by_symbol, left, right, merged, rank++, "tokenizer.json: ");
    }
    populate_byte_ids(impl->byte_ids, by_symbol, b2c, "tokenizer.json: ");
    return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_gguf(const gguf::File& file) {
    const auto* tokens = file.kv_string_array("tokenizer.ggml.tokens");
    if (tokens == nullptr || tokens->empty()) {
        throw std::invalid_argument("gguf: missing tokenizer.ggml.tokens");
    }
    const std::size_t vocab_size = tokens->size();
    const std::vector<std::int32_t> token_types = read_gguf_token_types(file, vocab_size);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    auto impl = std::make_shared<Impl>();
    impl->special.assign(vocab_size, false);
    impl->added.assign(vocab_size, false);
    impl->bos_id = read_gguf_token_id(file, "tokenizer.ggml.bos_token_id", vocab_size);
    impl->eos_id = read_gguf_token_id(file, "tokenizer.ggml.eos_token_id", vocab_size);
    if (const auto pre = file.kv_string("tokenizer.ggml.pre")) {
        impl->pre_tokenizer = std::string(*pre);
        if (pre->starts_with("qwen")) {
            impl->split_rule = SplitRule::qwen2;
        } else if (*pre == "joyai-llm") {
            impl->split_rule = SplitRule::cjk_numeric_v1;
        } else if (*pre == "tekken" || pre->starts_with("tekken-")) {
            impl->split_rule = SplitRule::tekken_v15;
        }
    }

    StringIdMap by_symbol;
    by_symbol.reserve(vocab_size);
    std::vector<std::string> raw_tokens(vocab_size);
    std::vector<bool> in_vocab(vocab_size, false);

    std::string decoded_bytes;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const std::string& symbol = (*tokens)[i];
        const auto id = static_cast<std::int32_t>(i);
        const std::int32_t ttype = token_types.empty() ? 0 : token_types[i];
        bool is_added_token = false;
        bool is_special_token = false;
        if (ttype == k_gguf_token_control || ttype == k_gguf_token_unused) {
            is_added_token = true;
            is_special_token = true;
        } else if (ttype == k_gguf_token_user_defined) {
            is_added_token = true;
            is_special_token = false;
        } else if (token_types.empty()) {
            const bool looks_special = symbol.size() >= 5u && symbol.starts_with("<|") && symbol.ends_with("|>");
            if (looks_special || !try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                is_added_token = true;
                is_special_token = true;
            }
        }

        if (is_added_token) {
            if (symbol.empty()) throw std::invalid_argument("gguf: empty added token");
            raw_tokens[i] = symbol;
            impl->special[i] = is_special_token;
            impl->added[i] = true;
            impl->max_added_bytes = std::max(impl->max_added_bytes, symbol.size());
            impl->added_tokens.push_back(AddedToken{id, symbol, is_special_token});
        } else {
            if (!try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                throw std::invalid_argument("gguf: vocabulary token outside the byte-level alphabet");
            }
            by_symbol.emplace(symbol, id);
            in_vocab[i] = true;
            raw_tokens[i] = std::move(decoded_bytes);
            decoded_bytes.clear();
        }
    }
    impl->build_vocab_storage(raw_tokens, in_vocab, false, "");
    impl->added_buckets.build(impl->added_tokens);

    if (const auto* merges = file.kv_string_array("tokenizer.ggml.merges")) {
        impl->merges.reset(merges->size());
        std::string merged;
        std::int32_t rank = 0;
        for (const std::string& pair : *merges) {
            const std::string_view sv(pair);
            const std::size_t space = sv.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("gguf: malformed merge");
            const std::string_view left = sv.substr(0, space);
            const std::string_view right = sv.substr(space + 1);
            insert_merge_pair(impl->merges, by_symbol, left, right, merged, rank++, "gguf: ");
        }
    } else {
        impl->merges.reset(0);
    }

    populate_byte_ids(impl->byte_ids, by_symbol, b2c, "gguf: ");
    return Tokenizer(std::move(impl));
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    if (!impl_) return ids;
    ids.reserve(text.size() / 3u + 1u);
    if (!special) {
        impl_->encode_ordinary(text, ids);
        return ids;
    }
    encode_special(text, ids, nullptr, 0);
    return ids;
}

void Tokenizer::encode_special(std::string_view text, std::vector<int32_t>& ids,
                               std::vector<TokenBoundary>* boundaries,
                               std::size_t byte_base) const {
    if (!impl_ || text.empty()) return;
    if (impl_->added_buckets.buckets.empty()) {
        impl_->encode_ordinary(text, ids);
        return;
    }
    std::size_t ordinary_begin = 0;
    std::size_t pos = 0;
    std::size_t match_pos = 0;
    std::int32_t added_idx = -1;
    while (impl_->added_buckets.find_next(text, pos, match_pos, added_idx)) {
        if (match_pos > ordinary_begin) {
            impl_->encode_ordinary(text.substr(ordinary_begin, match_pos - ordinary_begin), ids);
        }
        const AddedToken& token = impl_->added_tokens[static_cast<std::size_t>(added_idx)];
        ids.push_back(token.id);
        pos = match_pos + token.content.size();
        ordinary_begin = pos;
        if (boundaries != nullptr) boundaries->push_back(TokenBoundary{byte_base + pos, ids.size()});
    }
    if (ordinary_begin < text.size()) {
        impl_->encode_ordinary(text.substr(ordinary_begin), ids);
    }
}

std::size_t Tokenizer::max_added_token_bytes() const noexcept {
    return impl_ ? impl_->max_added_bytes : 0u;
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    if (!impl_ || ids.empty()) return {};
    const std::size_t vocab_count = impl_->vocab_count;
    const std::uint32_t* offsets = impl_->token_offsets.data();
    const char* arena = impl_->vocab_arena.data();
    std::size_t total_bytes = 0;
    for (const std::int32_t id : ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
            const auto idx = static_cast<std::size_t>(id);
            total_bytes += static_cast<std::size_t>(offsets[idx + 1u] - offsets[idx]);
        }
    }
    std::string out(total_bytes + 8u, '\0');
    char* dst = out.data();
    for (const std::int32_t id : ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < vocab_count) {
            const auto idx = static_cast<std::size_t>(id);
            const std::uint32_t start = offsets[idx];
            const std::size_t len = static_cast<std::size_t>(offsets[idx + 1u] - start);
            if (len <= 8u) {
                std::uint64_t word = 0;
                std::memcpy(&word, arena + start, 8u);
                std::memcpy(dst, &word, 8u);
                dst += len;
            } else {
                std::memcpy(dst, arena + start, len);
                dst += len;
            }
        }
    }
    out.resize(total_bytes);
    return out;
}

std::string Tokenizer::decode_lossy(std::span<const int32_t> ids) const {
    std::string out = decode(ids);
    if (is_all_ascii(out) || uni::is_valid_utf8(out)) return out;
    return uni::utf8_lossy(out);
}

std::string Tokenizer::token_bytes(int32_t id) const { return std::string(token_bytes_view(id)); }

std::string_view Tokenizer::token_bytes_view(int32_t id) const noexcept {
    return impl_ ? impl_->token_view(id) : std::string_view{};
}

std::optional<int32_t> Tokenizer::token_id(std::string_view added_token) const {
    if (!impl_) return std::nullopt;
    const std::int32_t idx = impl_->added_buckets.lookup_added_index(added_token);
    if (idx < 0) return std::nullopt;
    return impl_->added_tokens[static_cast<std::size_t>(idx)].id;
}

std::optional<int32_t> Tokenizer::bos_token_id() const noexcept {
    return impl_ ? impl_->bos_id : std::nullopt;
}

std::optional<int32_t> Tokenizer::eos_token_id() const noexcept {
    return impl_ ? impl_->eos_id : std::nullopt;
}

std::string_view Tokenizer::pre_tokenizer() const noexcept {
    return impl_ ? std::string_view(impl_->pre_tokenizer) : std::string_view{};
}

Tokenizer::SplitRule Tokenizer::split_rule() const noexcept {
    return impl_ ? impl_->split_rule : SplitRule::gpt4_o200k;
}

bool Tokenizer::is_special(int32_t id) const noexcept {
    return impl_ && id >= 0 && static_cast<std::size_t>(id) < impl_->special.size() &&
           impl_->special[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_added(int32_t id) const noexcept {
    return impl_ && id >= 0 && static_cast<std::size_t>(id) < impl_->added.size() &&
           impl_->added[static_cast<std::size_t>(id)];
}

const std::vector<AddedToken>& Tokenizer::added_tokens() const noexcept {
    static const std::vector<AddedToken> k_empty;
    return impl_ ? impl_->added_tokens : k_empty;
}

std::size_t Tokenizer::vocab_size() const noexcept { return impl_ ? impl_->vocab_count : 0u; }

}  // namespace seppia::text
