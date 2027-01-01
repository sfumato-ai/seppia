#include "cli/args.h"
#include "cli/doctor.h"
#include "cli/history.h"
#include "core/os.h"
#include "spec/dflash2/config.h"
#include "spec/suffix.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

namespace kd = seppia::models::inkling2::kernels;
namespace history = seppia::cli::history;

kd::TreeProposal make_linear_tree(int32_t anchor, const int32_t (&toks)[kd::k_gamma], int m) {
    kd::TreeProposal tp{};
    tp.tokens[0] = anchor;
    tp.mask[0] = 1u;
    tp.pos_delta[0] = 0;
    tp.parent[0] = -1;
    tp.reach_prob[0] = 1.0f;
    for (int i = 0; i < kd::k_gamma; ++i) {
        tp.tokens[i + 1] = toks[i];
        tp.mask[i + 1] = (uint64_t{1} << (i + 2)) - 1ULL;
        tp.pos_delta[i + 1] = static_cast<int8_t>(i + 1);
        tp.parent[i + 1] = static_cast<int8_t>(i);
        tp.reach_prob[i + 1] = 0.5f;
    }
    tp.selected_m = m;
    tp.is_tree = 0;
    return tp;
}

void verify_tree_invariants(const kd::TreeProposal& tp) {
    SEPPIA_TEST_CHECK(tp.selected_m == 2 || tp.selected_m == 4 || tp.selected_m == 8);
    SEPPIA_TEST_EQ(tp.parent[0], int8_t{-1});
    SEPPIA_TEST_EQ(tp.pos_delta[0], int8_t{0});
    SEPPIA_TEST_EQ(tp.mask[0], uint64_t{1});
    bool linear = true;
    for (int i = 1; i < tp.selected_m; ++i) {
        const int p = tp.parent[i];
        SEPPIA_TEST_CHECK(p >= 0 && p < i);
        SEPPIA_TEST_EQ(tp.pos_delta[i], static_cast<int8_t>(tp.pos_delta[p] + 1));
        SEPPIA_TEST_EQ(tp.mask[i], tp.mask[p] | (uint64_t{1} << i));
        if (p != i - 1) linear = false;
        for (int j = 1; j < i; ++j) {
            if (tp.parent[j] == p) SEPPIA_TEST_CHECK(tp.tokens[j] != tp.tokens[i]);
        }
    }
    SEPPIA_TEST_EQ(tp.is_tree, linear ? 0 : 1);
}

void test_tier1_longest_and_freq() {
    seppia::spec::SuffixIndex idx;
    const std::vector<int32_t> stream = {
        10, 20, 30, 99, 98,
        1,  10, 20, 30, 77, 78,
        2,  10, 20, 30, 77, 78,
        3,  50, 10, 20, 30, 66, 65, 64, 63,
        4,  50, 10, 20, 30,
    };
    idx.append(0, stream);
    const seppia::spec::SuffixMatch longest = idx.lookup();
    SEPPIA_TEST_EQ(longest.match_len, 4);
    SEPPIA_TEST_CHECK(!longest.from_corpus);
    SEPPIA_TEST_CHECK(longest.count >= 4);
    SEPPIA_TEST_EQ(longest.tokens[0], 66);
    SEPPIA_TEST_EQ(longest.tokens[1], 65);
    SEPPIA_TEST_EQ(longest.tokens[2], 64);
    SEPPIA_TEST_EQ(longest.tokens[3], 63);

    const std::vector<int32_t> q_freq = {999, 10, 20, 30};
    const seppia::spec::SuffixMatch freq = idx.lookup(q_freq);
    SEPPIA_TEST_EQ(freq.match_len, 3);
    SEPPIA_TEST_EQ(freq.tokens[0], 77);
    SEPPIA_TEST_EQ(freq.tokens[1], 78);
    SEPPIA_TEST_EQ(freq.support, 2);
    SEPPIA_TEST_EQ(freq.total_ties, 4);
    SEPPIA_TEST_CHECK(!freq.is_strong());
    SEPPIA_TEST_CHECK(freq.is_d1_candidate(2));

    seppia::spec::SuffixMatch split_tie{};
    split_tie.count = 4;
    split_tie.match_len = 4;
    split_tie.support = 1;
    split_tie.total_ties = 4;
    SEPPIA_TEST_CHECK(!split_tie.is_d1_candidate(2));
    split_tie.support = 2;
    SEPPIA_TEST_CHECK(split_tie.is_d1_candidate(2));
    split_tie.match_len = 7;
    SEPPIA_TEST_CHECK(split_tie.is_strong());
    split_tie.from_corpus = true;
    SEPPIA_TEST_CHECK(!split_tie.is_strong());
    split_tie.match_len = 8;
    SEPPIA_TEST_CHECK(split_tie.is_strong());

    idx.save_checkpoint();
    const std::vector<int32_t> extra = {88, 89, 90, 91};
    idx.append(static_cast<int>(stream.size()), extra);
    SEPPIA_TEST_EQ(idx.size(), stream.size() + extra.size());
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), stream.size());
    const seppia::spec::SuffixMatch after_ckpt = idx.lookup();
    SEPPIA_TEST_EQ(after_ckpt.match_len, 4);
    SEPPIA_TEST_EQ(after_ckpt.tokens[0], 66);

    idx.append(10, std::vector<int32_t>{-5, 10, 20, 30});
    SEPPIA_TEST_EQ(idx.size(), std::size_t{14});
    idx.save_checkpoint();
    idx.reset();
    idx.save_checkpoint();
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});
    SEPPIA_TEST_EQ(idx.lookup().count, 0);
    idx.append(0, std::vector<int32_t>{10, 20, 30, 40});
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});
    SEPPIA_TEST_EQ(idx.lookup().count, 0);
}

void test_tier2_mmap_and_validation() {
    seppia::test::TempDir tmp("seppia_test_suffix_r7");
    const auto bin_path = tmp.child("corpus.bin");
    const auto bad_path = tmp.child("bad.bin");

    std::vector<int32_t> corpus = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 99, 98, -1,
        50, 51, 52, 53, -1, 60, 61, 62, 63,
    };
    seppia::spec::SuffixIndex::write_corpus_file(bin_path, corpus);

    {
        seppia::spec::SuffixIndex idx;
        idx.load_corpus(bin_path);
        SEPPIA_TEST_CHECK(idx.has_corpus());
        SEPPIA_TEST_CHECK(idx.corpus_fingerprint() != 0);

        const std::vector<int32_t> q = {11, 12, 13, 14, 15, 16, 17, 18};
        const seppia::spec::SuffixMatch m2 = idx.lookup(q);
        SEPPIA_TEST_CHECK(m2.from_corpus);
        SEPPIA_TEST_EQ(m2.match_len, 8);
        SEPPIA_TEST_EQ(m2.count, 4);
        SEPPIA_TEST_EQ(m2.tokens[0], 19);
        SEPPIA_TEST_EQ(m2.tokens[1], 20);
        SEPPIA_TEST_EQ(m2.tokens[2], 21);
        SEPPIA_TEST_EQ(m2.tokens[3], 22);

        const std::vector<int32_t> q_boundary = {50, 51, 52, 53};
        SEPPIA_TEST_EQ(idx.lookup(q_boundary).count, 0);

        idx.append(0, std::vector<int32_t>{12, 13, 14, 15, 16, 17, 18, 700, 701});
        const seppia::spec::SuffixMatch t1_pref = idx.lookup(q);
        SEPPIA_TEST_CHECK(!t1_pref.from_corpus);
        SEPPIA_TEST_EQ(t1_pref.match_len, 7);
        SEPPIA_TEST_EQ(t1_pref.tokens[0], 700);

        idx.reset();
        idx.append(0, std::vector<int32_t>{14, 15, 16, 17, 18, 700, 701});
        const seppia::spec::SuffixMatch t2_wins = idx.lookup(q);
        SEPPIA_TEST_CHECK(t2_wins.from_corpus);
        SEPPIA_TEST_EQ(t2_wins.match_len, 8);
        SEPPIA_TEST_EQ(t2_wins.tokens[0], 19);

        auto write_bytes = [&](const std::vector<uint8_t>& bytes) {
            std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        };
        auto expect_both_reject = [&](const std::filesystem::path& p) {
            SEPPIA_TEST_THROWS(idx.load_corpus(p), std::runtime_error);
            SEPPIA_TEST_THROWS((void)seppia::spec::probe_suffix_corpus(p), std::runtime_error);
        };

        const seppia::spec::SuffixCorpusInfo valid_info =
            seppia::spec::probe_suffix_corpus(bin_path);
        SEPPIA_TEST_EQ(valid_info.num_tokens, static_cast<uint64_t>(corpus.size()));
        SEPPIA_TEST_CHECK(valid_info.num_entries > 0);
        SEPPIA_TEST_EQ(valid_info.file_bytes,
                       static_cast<uint64_t>(std::filesystem::file_size(bin_path)));

        write_bytes({1, 2, 3});
        expect_both_reject(bad_path);

        seppia::spec::SuffixCorpusHeader bad_hdr{};
        std::vector<uint8_t> raw(sizeof(bad_hdr));
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 4;
        bad_hdr.num_entries = 0;
        std::vector<uint8_t> zero_entries(sizeof(bad_hdr) + 16, 0);
        std::memcpy(zero_entries.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(zero_entries);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.magic[0] = 'X';
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.endian_tag = 0x04030201u;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.version = 99;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 100;
        bad_hdr.num_entries = 50;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 4;
        bad_hdr.num_entries = 2;
        bad_hdr.sa_offset = 0;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 4;
        bad_hdr.num_entries = 2;
        bad_hdr.max_depth = 2;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        bad_hdr = seppia::spec::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 4;
        bad_hdr.num_entries = 2;
        bad_hdr.max_depth = static_cast<uint32_t>(seppia::spec::k_suffix_max_match) + 1;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        expect_both_reject(bad_path);

        {
            std::vector<uint8_t> overlap(sizeof(seppia::spec::SuffixCorpusHeader) + 16, 0);
            seppia::spec::SuffixCorpusHeader oh{};
            oh.num_tokens = 4;
            oh.num_entries = 2;
            oh.tokens_offset = sizeof(seppia::spec::SuffixCorpusHeader);
            oh.sa_offset = sizeof(seppia::spec::SuffixCorpusHeader) + 4;
            std::memcpy(overlap.data(), &oh, sizeof(oh));
            write_bytes(overlap);
            expect_both_reject(bad_path);
        }

        {
            const std::vector<int32_t> empty_toks;
            SEPPIA_TEST_THROWS(
                seppia::spec::SuffixIndex::write_corpus_file(tmp.child("empty.bin"), empty_toks),
                std::runtime_error);
            SEPPIA_TEST_CHECK(!std::filesystem::exists(tmp.child("empty.bin")));
            const std::vector<int32_t> sep_only = {-1, -1, -1};
            SEPPIA_TEST_THROWS(
                seppia::spec::SuffixIndex::write_corpus_file(tmp.child("sep.bin"), sep_only),
                std::runtime_error);
            SEPPIA_TEST_CHECK(!std::filesystem::exists(tmp.child("sep.bin")));
        }

        {
            std::ifstream in(bin_path, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                       std::istreambuf_iterator<char>());
            seppia::spec::SuffixCorpusHeader ch{};
            std::memcpy(&ch, bytes.data(), sizeof(ch));
            auto* sa = reinterpret_cast<uint32_t*>(bytes.data() + ch.sa_offset);
            const auto* toks = reinterpret_cast<const int32_t*>(bytes.data() + ch.tokens_offset);
            bool corrupted = false;
            int seen = 0;
            for (uint64_t i = 1; i + 1 < ch.num_entries; ++i) {
                if (toks[sa[i]] == 18 && ++seen == 2) {
                    sa[i] = 0xFFFFFFFFu;
                    corrupted = true;
                    break;
                }
            }
            SEPPIA_TEST_CHECK(corrupted);
            write_bytes(bytes);

            seppia::spec::SuffixIndex corrupt_idx;
            SEPPIA_TEST_THROWS(corrupt_idx.load_corpus(bad_path), std::runtime_error);
        }
    }
}

void test_tree_graft_topology() {
    int32_t scratch[kd::k_gamma]{};
    const int32_t dtoks[kd::k_gamma] = {10, 20, 30, 40, 50, 60, 70};

    {
        kd::TreeProposal tp = make_linear_tree(1, dtoks, 2);
        kd::SuffixGraft sg{{10, 20, 30, 40, 50, 60, 70}, 7, 8, 1};
        SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, sg, scratch));
        verify_tree_invariants(tp);
        SEPPIA_TEST_EQ(tp.selected_m, 8);
        SEPPIA_TEST_EQ(tp.is_tree, 0);
    }

    {
        kd::TreeProposal tp = make_linear_tree(1, dtoks, 2);
        kd::SuffixGraft sg{{99, 98, 97, 96, 95, 94, 93}, 7, 6, 0};
        SEPPIA_TEST_CHECK(!kd::graft_suffix_plan(tp, sg, scratch));
        SEPPIA_TEST_EQ(tp.selected_m, 2);
        SEPPIA_TEST_EQ(tp.is_tree, 0);
    }

    for (int orig_m : {2, 4, 8}) {
        for (int g : {0, 1, 2, 3}) {
            kd::TreeProposal tp = make_linear_tree(7, dtoks, orig_m);
            kd::SuffixGraft sg{};
            sg.count = 7;
            sg.match_len = 9;
            sg.strong_upgrade = 1;
            for (int k = 0; k < 7; ++k) sg.tokens[k] = (k < g) ? dtoks[k] : (500 + k);
            SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, sg, scratch));
            verify_tree_invariants(tp);
            SEPPIA_TEST_EQ(tp.selected_m, 8);
            SEPPIA_TEST_EQ(tp.is_tree, 1);
            int branch_node = -1;
            for (int i = g + 1; i < 8; ++i) {
                if (tp.parent[i] == g && tp.tokens[i] == 500 + g) branch_node = i;
            }
            SEPPIA_TEST_CHECK(branch_node > g + 1);
        }
    }

    {
        kd::TreeProposal tp = make_linear_tree(7, dtoks, 4);
        kd::SuffixGraft weak_sg{{10, 800, 801, 802, 0, 0, 0}, 4, 5, 0};
        SEPPIA_TEST_CHECK(!kd::graft_suffix_plan(tp, weak_sg, scratch));
        SEPPIA_TEST_EQ(tp.selected_m, 4);
        SEPPIA_TEST_EQ(tp.is_tree, 0);

        kd::SuffixGraft short_strong{{10, 800, 801, 0, 0, 0, 0}, 3, 7, 1};
        SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, short_strong, scratch));
        verify_tree_invariants(tp);
        SEPPIA_TEST_EQ(tp.selected_m, 4);
        SEPPIA_TEST_EQ(tp.is_tree, 1);
        SEPPIA_TEST_EQ(tp.tokens[1], 10);
        SEPPIA_TEST_EQ(tp.tokens[2], 20);
        SEPPIA_TEST_EQ(tp.tokens[3], 800);
        SEPPIA_TEST_EQ(tp.parent[3], int8_t{1});
    }
}

void test_lookup_latency_budget() {
    seppia::spec::SuffixIndex idx;
    std::vector<int32_t> stream(65536);
    for (std::size_t i = 0; i < stream.size(); ++i) {
        stream[i] = static_cast<int32_t>((i * 2654435761u) % 4096u);
    }
    for (int k = 0; k < 16; ++k) {
        stream[65520 + static_cast<std::size_t>(k)] = stream[1000 + static_cast<std::size_t>(k)];
    }
    idx.append(0, stream);

    int hits = 0;
    for (int i = 0; i < 1000; ++i) {
        hits += idx.lookup().match_len;
    }
    SEPPIA_TEST_CHECK(hits >= 16000);
}

void test_suffix_128k_append_lookup_budget() {
    constexpr int k_prefill = 129114;
    constexpr int k_chunk = 2048;
    constexpr int k_rounds = 200;
    constexpr int k_round_toks = 5;

    std::vector<int32_t> prompt(static_cast<std::size_t>(k_prefill));
    for (int i = 0; i < k_prefill; ++i) {
        prompt[static_cast<std::size_t>(i)] =
            static_cast<int32_t>((static_cast<uint32_t>(i) * 2654435761u) % 32768u);
    }

    seppia::spec::SuffixIndex idx(262144, 0);
    for (int off = 0; off < k_prefill; off += k_chunk) {
        const int n = std::min(k_chunk, k_prefill - off);
        idx.append(off, std::span<const int32_t>(prompt.data() + off, static_cast<std::size_t>(n)));
    }
    SEPPIA_TEST_EQ(idx.size(), static_cast<std::size_t>(k_prefill));

    std::array<int32_t, seppia::spec::k_suffix_wide_max_tokens> wide_out{};
    std::array<int32_t, k_round_toks> round_toks{};
    int pos = k_prefill;
    int match_sum = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < k_rounds; ++r) {
        for (int j = 0; j < k_round_toks; ++j) {
            round_toks[static_cast<std::size_t>(j)] =
                static_cast<int32_t>(50000 + r * k_round_toks + j);
        }
        idx.append(pos, round_toks);
        pos += k_round_toks;
        const seppia::spec::SuffixWideMatch m = idx.lookup_wide(wide_out);
        match_sum += m.match_len;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_round =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(k_rounds);
    SEPPIA_TEST_EQ(idx.size(), static_cast<std::size_t>(k_prefill + k_rounds * k_round_toks));
    SEPPIA_TEST_CHECK(match_sum >= 0);

    std::vector<int32_t> tail_copy(prompt.begin() + 4096, prompt.begin() + 4096 + 16);
    idx.append(pos, tail_copy);
    const seppia::spec::SuffixWideMatch hit = idx.lookup_wide(wide_out);
    SEPPIA_TEST_CHECK(hit.match_len >= 16);
    SEPPIA_TEST_CHECK(hit.count >= 16);
    SEPPIA_TEST_EQ(wide_out[0], prompt[4096 + 16]);

#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    SEPPIA_TEST_CHECK(us_per_round < 50.0);
#else
    SEPPIA_TEST_CHECK(us_per_round < 500.0);
#endif
}

bool redacted(const std::string& input, const std::string& secret) {
    std::size_t hits = 0;
    const std::string out = history::scrub(input, &hits);
    return hits > 0 && out.find(secret) == std::string::npos;
}

void test_history_scrub() {
    const std::string tail = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";
    SEPPIA_TEST_CHECK(redacted("key sk-" + tail + " end", "sk-" + tail));
    SEPPIA_TEST_CHECK(redacted("ANTHROPIC=sk-ant-api03-" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("hf_" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("ghp_" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("gho_" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("ghs_" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("github_pat_11ABCDEFG_" + tail, tail));
    SEPPIA_TEST_CHECK(redacted("aws AKIAIOSFODNN7EXAMPLE.", "AKIAIOSFODNN7EXAMPLE"));
    SEPPIA_TEST_CHECK(redacted("xoxb-1234567890-abcdefghij", "xoxb-1234567890"));
    SEPPIA_TEST_CHECK(redacted("AIzaSyA-" + tail, tail));
    const std::string jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N";
    SEPPIA_TEST_CHECK(redacted("auth " + jwt + " ok", "eyJzdWIi"));
    const std::string pem =
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\nabc\n-----END RSA PRIVATE KEY-----";
    std::size_t pem_hits = 0;
    SEPPIA_TEST_EQ(history::scrub("x\n" + pem + "\ny", &pem_hits), std::string("x\n[REDACTED]\ny"));
    SEPPIA_TEST_EQ(pem_hits, std::size_t{1});
    SEPPIA_TEST_EQ(history::scrub("Authorization: Bearer abcDEF123456.xyz"),
                   std::string("Authorization: Bearer [REDACTED]"));
    SEPPIA_TEST_EQ(history::scrub("api_key=abc123def456"), std::string("api_key=[REDACTED]"));
    SEPPIA_TEST_EQ(history::scrub("apikey: zz9988yy77"), std::string("apikey: [REDACTED]"));
    SEPPIA_TEST_EQ(history::scrub("password=hunter22"), std::string("password=[REDACTED]"));
    SEPPIA_TEST_EQ(history::scrub("{\"secret\": \"s3cr3tvalue\"}"),
                   std::string("{\"secret\": \"[REDACTED]\"}"));
    SEPPIA_TEST_EQ(history::scrub("GH_TOKEN=a1b2c3d4e5f6"), std::string("GH_TOKEN=[REDACTED]"));
    SEPPIA_TEST_EQ(history::scrub("img data:image/png;base64,iVBORw0KGgo= done"),
                   std::string("img [BLOB] done"));
    std::string hex;
    for (int i = 0; i < 40; ++i) hex += "deadbeef0123"[i % 12];
    for (int i = 0; i < 100; ++i) hex += "0123456789abcdef"[i % 16];
    SEPPIA_TEST_EQ(history::scrub("sha " + hex + " ok"), std::string("sha [BLOB] ok"));

    const std::string code =
        "def task_runner(token: str, password: str) -> None:\n"
        "    token = tok.next()\n"
        "    max_tokens = 512\n"
        "    secret = os.environ\n"
        "    url = f\"Bearer {token}\"\n"
        "    skip-list task-sk-short ghp_x AKIA123 eyJ.eyJ.x\n"
        "    path = \"src/models/common/suffix.cpp\"\n"
        "    print(\"password: Enter your password\")\n";
    std::size_t hits = 0;
    SEPPIA_TEST_EQ(history::scrub(code, &hits), code);
    SEPPIA_TEST_EQ(hits, std::size_t{0});
}

void test_history_parsers() {
    SEPPIA_TEST_EQ(history::parse_duration_ms("90d"), int64_t{90} * 86'400'000);
    SEPPIA_TEST_EQ(history::parse_duration_ms("30d"), int64_t{30} * 86'400'000);
    SEPPIA_TEST_EQ(history::parse_duration_ms("12h"), int64_t{12} * 3'600'000);
    SEPPIA_TEST_EQ(history::parse_duration_ms("45m"), int64_t{45} * 60'000);
    SEPPIA_TEST_EQ(history::parse_duration_ms("2w"), int64_t{14} * 86'400'000);
    SEPPIA_TEST_THROWS(history::parse_duration_ms("90"), std::invalid_argument);
    SEPPIA_TEST_THROWS(history::parse_duration_ms("d"), std::invalid_argument);
    SEPPIA_TEST_THROWS(history::parse_duration_ms("-3d"), std::invalid_argument);
    SEPPIA_TEST_THROWS(history::parse_duration_ms("5y"), std::invalid_argument);
    SEPPIA_TEST_THROWS(history::parse_duration_ms("99999999999999999w"), std::invalid_argument);
    SEPPIA_TEST_EQ(history::parse_count("16M"), int64_t{16'000'000});
    SEPPIA_TEST_EQ(history::parse_count("500k"), int64_t{500'000});
    SEPPIA_TEST_EQ(history::parse_count("1234"), int64_t{1234});
    SEPPIA_TEST_THROWS(history::parse_count("lots"), std::invalid_argument);

    SEPPIA_TEST_EQ(history::parse_iso8601_ms("1970-01-01T00:00:00Z").value_or(-1), int64_t{0});
    SEPPIA_TEST_EQ(history::parse_iso8601_ms("2024-02-29T12:34:56.789Z").value_or(-1),
                   int64_t{1709210096789});
    SEPPIA_TEST_EQ(history::parse_iso8601_ms("2024-02-29T13:34:56.789+01:00").value_or(-1),
                   int64_t{1709210096789});
    SEPPIA_TEST_EQ(history::parse_iso8601_ms("2024-02-29T12:34:56.789123Z").value_or(-1),
                   int64_t{1709210096789});
    SEPPIA_TEST_CHECK(!history::parse_iso8601_ms("2024-13-01T00:00:00Z"));
    SEPPIA_TEST_CHECK(!history::parse_iso8601_ms("yesterday"));
    SEPPIA_TEST_CHECK(!history::parse_iso8601_ms("2024-02-29T12:34:56Zjunk"));
}

void test_history_claude_line() {
    history::Filter filter;
    filter.cutoff_ms = *history::parse_iso8601_ms("2025-01-01T00:00:00Z");
    const std::string line =
        R"({"type":"assistant","timestamp":"2025-06-01T10:00:00.000Z","message":{"role":"assistant","content":[)"
        R"({"type":"thinking","thinking":"hmm deep thought"},)"
        R"({"type":"text","text":"Let me look at the file."},)"
        R"({"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls -la"}}]}})";
    std::vector<history::Snippet> got = history::parse_claude_line(line, filter);
    SEPPIA_TEST_EQ(got.size(), std::size_t{2});
    SEPPIA_TEST_EQ(got[0].text, std::string("Let me look at the file."));
    SEPPIA_TEST_EQ(got[1].text, std::string(R"(Bash {"command":"ls -la"})"));
    SEPPIA_TEST_EQ(got[1].tool, std::string("Bash"));
    SEPPIA_TEST_EQ(got[0].time_ms, *history::parse_iso8601_ms("2025-06-01T10:00:00Z"));

    filter.thinking = true;
    SEPPIA_TEST_EQ(history::parse_claude_line(line, filter).size(), std::size_t{3});
    filter.thinking = false;
    filter.tools = false;
    SEPPIA_TEST_EQ(history::parse_claude_line(line, filter).size(), std::size_t{1});
    filter.tools = true;

    const std::string tool_result =
        R"({"type":"user","timestamp":"2025-06-01T10:00:01Z","message":{"role":"user","content":[)"
        R"({"type":"tool_result","tool_use_id":"t1","content":"total 0 assistant"}]}})";
    SEPPIA_TEST_CHECK(history::parse_claude_line(tool_result, filter).empty());
    const std::string old =
        R"({"type":"assistant","timestamp":"2024-06-01T10:00:00Z","message":{"content":[{"type":"text","text":"old"}]}})";
    SEPPIA_TEST_CHECK(history::parse_claude_line(old, filter).empty());
    SEPPIA_TEST_CHECK(history::parse_claude_line("{not json \"assistant\"", filter).empty());
}

void test_history_opencode_part() {
    const history::Filter filter;
    const std::optional<history::Snippet> text =
        history::parse_opencode_part(R"({"type":"text","text":"Running the tests now."})", filter);
    SEPPIA_TEST_CHECK(text.has_value());
    SEPPIA_TEST_EQ(text->text, std::string("Running the tests now."));
    const std::optional<history::Snippet> tool = history::parse_opencode_part(
        R"({"type":"tool","tool":"bash","callID":"c1","state":{"status":"completed",)"
        R"("input":{"command":"ctest"},"output":"SECRET_OUTPUT_BYTES"}})",
        filter);
    SEPPIA_TEST_CHECK(tool.has_value());
    SEPPIA_TEST_EQ(tool->tool, std::string("bash"));
    SEPPIA_TEST_EQ(tool->text, std::string(R"(bash {"command":"ctest"})"));
    SEPPIA_TEST_CHECK(tool->text.find("SECRET_OUTPUT_BYTES") == std::string::npos);
    const std::optional<history::Snippet> tool_top_input = history::parse_opencode_part(
        R"({"type":"tool","name":"bash","state":{"status":"completed"},"input":{"command":"pwd"}})",
        filter);
    SEPPIA_TEST_CHECK(tool_top_input.has_value());
    SEPPIA_TEST_EQ(tool_top_input->text, std::string(R"(bash {"command":"pwd"})"));
    SEPPIA_TEST_CHECK(!history::parse_opencode_part(R"({"type":"reasoning","text":"think"})", filter));
    SEPPIA_TEST_CHECK(!history::parse_opencode_part(R"({"type":"step-start"})", filter));
    history::Filter thinking;
    thinking.thinking = true;
    SEPPIA_TEST_CHECK(history::parse_opencode_part(R"({"type":"reasoning","text":"think"})", thinking));
}

void test_history_opencode_storage() {
    seppia::test::TempDir tmp("seppia_history");
    const auto storage = tmp.child("storage");
    seppia::test::write_text_file(
        storage / "message" / "ses_1" / "msg_a.json",
        R"({"id":"msg_a","sessionID":"ses_1","role":"assistant","time":{"created":2000}})");
    seppia::test::write_text_file(
        storage / "message" / "ses_1" / "msg_b.json",
        R"({"id":"msg_b","sessionID":"ses_1","role":"user","time":{"created":3000}})");
    seppia::test::write_text_file(
        storage / "message" / "ses_1" / "msg_c.json",
        R"({"id":"msg_c","sessionID":"ses_1","role":"assistant","time":{"created":500}})");
    seppia::test::write_text_file(storage / "part" / "msg_a" / "prt_1.json",
                                  R"({"type":"text","text":"first part"})");
    seppia::test::write_text_file(
        storage / "part" / "msg_a" / "prt_2.json",
        R"({"type":"tool","tool":"read","state":{"input":{"filePath":"a.cpp"},"output":"zz"}})");
    seppia::test::write_text_file(storage / "part" / "msg_b" / "prt_3.json",
                                  R"({"type":"text","text":"user said"})");
    seppia::test::write_text_file(storage / "part" / "msg_c" / "prt_4.json",
                                  R"({"type":"text","text":"too old"})");
    history::Filter filter;
    filter.cutoff_ms = 1000;
    const std::vector<history::Snippet> got = history::read_opencode(tmp.path(), filter);
    SEPPIA_TEST_EQ(got.size(), std::size_t{2});
    SEPPIA_TEST_EQ(got[0].text, std::string("first part"));
    SEPPIA_TEST_EQ(got[1].text, std::string(R"(read {"filePath":"a.cpp"})"));
    SEPPIA_TEST_EQ(got[0].time_ms, int64_t{2000});
}

struct TestSqliteApi {
    using OpenFn = int (*)(const char*, void**, int, const char*);
    using ExecFn = int (*)(void*, const char*, void*, void*, char**);
    using CloseFn = int (*)(void*);

    OpenFn open = nullptr;
    ExecFn exec = nullptr;
    CloseFn close = nullptr;

    static TestSqliteApi load() {
        void* lib =
            seppia::os::open_library({"libsqlite3.so.0", "libsqlite3.so", "libsqlite3.dylib",
                                      "/usr/lib/libsqlite3.dylib", "winsqlite3.dll", "sqlite3.dll"});
        SEPPIA_TEST_CHECK(lib != nullptr);
        TestSqliteApi api;
        api.open = reinterpret_cast<OpenFn>(seppia::os::library_symbol(lib, "sqlite3_open_v2"));
        api.exec = reinterpret_cast<ExecFn>(seppia::os::library_symbol(lib, "sqlite3_exec"));
        api.close = reinterpret_cast<CloseFn>(seppia::os::library_symbol(lib, "sqlite3_close_v2"));
        if (!api.close) {
            api.close = reinterpret_cast<CloseFn>(seppia::os::library_symbol(lib, "sqlite3_close"));
        }
        SEPPIA_TEST_CHECK(api.open && api.exec && api.close);
        return api;
    }

    void run_sql(const std::filesystem::path& db_path, const char* sql) const {
        void* db = nullptr;
        SEPPIA_TEST_EQ(open(seppia::os::path_utf8(db_path).c_str(), &db, 6, nullptr), 0);
        const int rc = exec(db, sql, nullptr, nullptr, nullptr);
        close(db);
        SEPPIA_TEST_EQ(rc, 0);
    }
};

std::string make_minimal_byte_tokenizer_json() {
    auto byte_sym = [](int b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            if (b < 0x80) return std::string(1, static_cast<char>(b));
            std::string s;
            s.push_back(static_cast<char>(0xC0 | (b >> 6)));
            s.push_back(static_cast<char>(0x80 | (b & 0x3F)));
            return s;
        }
        int cp = 256;
        for (int i = 0; i < b; ++i) {
            const bool printable =
                (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
            if (!printable) ++cp;
        }
        std::string s;
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        return s;
    };
    constexpr std::string_view k_split_pattern =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    nlohmann::json vocab = nlohmann::json::object();
    for (int b = 0; b < 256; ++b) vocab[byte_sym(b)] = b;
    return nlohmann::json{
        {"model",
         {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           nlohmann::json::array(
               {{{"type", "Split"},
                 {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                 {"behavior", "Isolated"},
                 {"invert", false}},
                {{"type", "ByteLevel"},
                 {"add_prefix_space", false},
                 {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", nlohmann::json::array()},
    }
        .dump();
}

void write_valid_storage(const std::filesystem::path& root, int64_t created_ms,
                         const std::string& text) {
    const auto storage = root / "storage";
    seppia::test::write_text_file(
        storage / "message" / "ses_1" / "msg_a.json",
        R"({"id":"msg_a","sessionID":"ses_1","role":"assistant","time":{"created":)" +
            std::to_string(created_ms) + R"(}})");
    seppia::test::write_text_file(
        storage / "part" / "msg_a" / "prt_1.json",
        nlohmann::json{{"type", "text"}, {"text", text}}.dump());
}

void test_history_opencode_db() {
    const TestSqliteApi sql = TestSqliteApi::load();

    {
        seppia::test::TempDir tmp("seppia_history_db_v1");
        sql.run_sql(
            tmp.child("opencode.db"),
            "CREATE TABLE message(id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);"
            "CREATE TABLE part(id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);"
            "INSERT INTO message VALUES('m1','s',1000,'{\"role\":\"user\"}');"
            "INSERT INTO message VALUES('m2','s',2000,'{\"role\":\"assistant\"}');"
            "INSERT INTO message VALUES('m3','s',3000,'{\"role\":\"assistant\"}');"
            "INSERT INTO message VALUES('m0','s',10,'{\"role\":\"assistant\"}');"
            "INSERT INTO part VALUES('p1','m1','s',1000,'{\"type\":\"text\",\"text\":\"user words\"}');"
            "INSERT INTO part VALUES('p2','m2','s',2000,'{\"type\":\"text\",\"text\":\"older answer\"}');"
            "INSERT INTO part VALUES('p3','m3','s',3000,'{\"type\":\"text\",\"text\":\"newest answer\"}');"
            "INSERT INTO part VALUES('p4','m3','s',3001,'{\"type\":\"tool\",\"tool\":\"edit\",\"state\":{\"input\":{\"x\":1},\"output\":\"big\"}}');"
            "INSERT INTO part VALUES('p5','m0','s',10,'{\"type\":\"text\",\"text\":\"ancient\"}');");

        SEPPIA_TEST_EQ(history::probe_opencode_db(tmp.child("opencode.db")),
                       history::OpencodeSchema::db_v1);
        history::Filter filter;
        filter.cutoff_ms = 100;
        const std::vector<history::Snippet> got =
            history::read_opencode_db(tmp.child("opencode.db"), filter);
        SEPPIA_TEST_EQ(got.size(), std::size_t{3});
        SEPPIA_TEST_EQ(got[0].text, std::string("newest answer"));
        SEPPIA_TEST_EQ(got[1].text, std::string(R"(edit {"x":1})"));
        SEPPIA_TEST_EQ(got[2].text, std::string("older answer"));
        SEPPIA_TEST_EQ(got[2].time_ms, int64_t{2000});
        SEPPIA_TEST_EQ(history::read_opencode(tmp.path(), filter).size(), std::size_t{3});
    }

    {
        seppia::test::TempDir tmp("seppia_history_db_v2");
        sql.run_sql(
            tmp.child("opencode.db"),
            "CREATE TABLE session_message("
            "  id TEXT PRIMARY KEY, session_id TEXT NOT NULL, type TEXT NOT NULL,"
            "  seq INTEGER NOT NULL, time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL,"
            "  data TEXT NOT NULL);"
            "CREATE TABLE session_part("
            "  message_id TEXT NOT NULL, session_id TEXT NOT NULL, ordinal INTEGER NOT NULL,"
            "  type TEXT NOT NULL, call_id TEXT, time_created INTEGER NOT NULL,"
            "  time_updated INTEGER NOT NULL, data TEXT NOT NULL,"
            "  PRIMARY KEY(message_id, ordinal));"
            "INSERT INTO session_message VALUES('m_usr','s1','user',1,4000,4000,'{\"text\":\"ignored user\"}');"
            "INSERT INTO session_message VALUES('m_old','s1','assistant',2,50,50,'{\"content\":[{\"type\":\"text\",\"text\":\"too old\"}]}');"
            "INSERT INTO session_message VALUES('m_parts','s1','assistant',3,3000,3000,'{\"content\":[{\"type\":\"text\",\"text\":\"SHOULD NOT DUPLICATE\"}]}');"
            "INSERT INTO session_message VALUES('m_inline','s1','assistant',4,2000,2000,"
            "  '{\"content\":[{\"type\":\"text\",\"text\":\"migrated inline text\"},"
            "                 {\"type\":\"tool\",\"name\":\"grep\",\"state\":{\"input\":{\"pattern\":\"v2\"}}}]}');"
            "INSERT INTO session_part VALUES('m_parts','s1',1,'tool','c1',3000,3000,"
            "  '{\"type\":\"tool\",\"id\":\"c1\",\"name\":\"bash\",\"state\":{\"status\":\"completed\",\"input\":{\"command\":\"ctest\"},\"content\":[{\"type\":\"text\",\"text\":\"LEAK\"}]}}');"
            "INSERT INTO session_part VALUES('m_parts','s1',0,'text',NULL,3000,3000,"
            "  '{\"type\":\"text\",\"text\":\"first by ordinal\"}');"
            "INSERT INTO session_part VALUES('m_parts','s1',2,'reasoning',NULL,3000,3000,"
            "  '{\"type\":\"reasoning\",\"text\":\"v2 deep thought\"}');");

        SEPPIA_TEST_EQ(history::probe_opencode_db(tmp.child("opencode.db")),
                       history::OpencodeSchema::db_v2);

        history::Filter filter;
        filter.cutoff_ms = 100;
        const std::vector<history::Snippet> got = history::read_opencode(tmp.path(), filter);
        SEPPIA_TEST_EQ(got.size(), std::size_t{4});
        SEPPIA_TEST_EQ(got[0].text, std::string("first by ordinal"));
        SEPPIA_TEST_EQ(got[1].tool, std::string("bash"));
        SEPPIA_TEST_EQ(got[1].text, std::string(R"(bash {"command":"ctest"})"));
        SEPPIA_TEST_CHECK(got[1].text.find("LEAK") == std::string::npos);
        SEPPIA_TEST_EQ(got[2].text, std::string("migrated inline text"));
        SEPPIA_TEST_EQ(got[3].tool, std::string("grep"));
        SEPPIA_TEST_EQ(got[3].text, std::string(R"(grep {"pattern":"v2"})"));
        for (const history::Snippet& s : got) {
            SEPPIA_TEST_CHECK(s.text.find("SHOULD NOT DUPLICATE") == std::string::npos);
        }

        filter.thinking = true;
        const std::vector<history::Snippet> with_think = history::read_opencode(tmp.path(), filter);
        SEPPIA_TEST_EQ(with_think.size(), std::size_t{5});
        SEPPIA_TEST_EQ(with_think[2].text, std::string("v2 deep thought"));
    }
}

void test_history_opencode_zero_silent_fallback() {
    const TestSqliteApi sql = TestSqliteApi::load();
    history::Filter filter;
    filter.cutoff_ms = 100;

    auto verify_throws_with_valid_storage = [&](const char* tag, auto make_bad_db) {
        seppia::test::TempDir tmp(tag);
        write_valid_storage(tmp.path(), 5000, "fallback storage text");
        make_bad_db(tmp.child("opencode.db"));
        SEPPIA_TEST_THROWS((void)history::probe_opencode_db(tmp.child("opencode.db")),
                           std::runtime_error);
        SEPPIA_TEST_THROWS((void)history::read_opencode(tmp.path(), filter), std::runtime_error);
    };

    verify_throws_with_valid_storage("seppia_oc_notadb", [](const std::filesystem::path& db) {
        seppia::test::write_text_file(db, "definitely not a sqlite database header");
    });

    verify_throws_with_valid_storage("seppia_oc_zero", [](const std::filesystem::path& db) {
        std::ofstream f(db, std::ios::binary | std::ios::trunc);
        SEPPIA_TEST_CHECK(f.good());
    });

    verify_throws_with_valid_storage("seppia_oc_trunc", [&](const std::filesystem::path& db) {
        sql.run_sql(db, "CREATE TABLE session_message(id TEXT);");
        std::ifstream in(db, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
        SEPPIA_TEST_CHECK(bytes.size() > 64);
        bytes.resize(64);
        std::ofstream out(db, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    });

    verify_throws_with_valid_storage("seppia_oc_half", [&](const std::filesystem::path& db) {
        sql.run_sql(db,
                    "CREATE TABLE session_message(id TEXT PRIMARY KEY, type TEXT, time_created INTEGER, data TEXT);");
    });

    verify_throws_with_valid_storage("seppia_oc_v3", [&](const std::filesystem::path& db) {
        sql.run_sql(db, "CREATE TABLE session_v3(id TEXT PRIMARY KEY, payload TEXT);");
    });

    verify_throws_with_valid_storage("seppia_oc_badcol", [&](const std::filesystem::path& db) {
        sql.run_sql(
            db,
            "CREATE TABLE session_message(id TEXT PRIMARY KEY, type TEXT, time_created INTEGER, data TEXT);"
            "CREATE TABLE session_part(message_id TEXT, data TEXT);");
    });
}

void test_history_opencode_multipage_corrupt_and_wal_lock() {
    const TestSqliteApi sql = TestSqliteApi::load();
    history::Filter filter;
    filter.cutoff_ms = 0;

    {
        seppia::test::TempDir tmp("seppia_oc_lastpage_corrupt");
        const auto db = tmp.child("opencode.db");
        std::string setup =
            "PRAGMA page_size = 4096;"
            "CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, time_updated INTEGER, data TEXT);"
            "CREATE TABLE session_part(message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT, PRIMARY KEY(message_id, ordinal));"
            "BEGIN;";
        const std::string payload(1500, 'A');
        for (int i = 0; i < 40; ++i) {
            setup += "INSERT INTO session_message VALUES('m" + std::to_string(i) +
                     "','s1','assistant'," + std::to_string(i) + "," +
                     std::to_string(1000 + i) + "," + std::to_string(1000 + i) + ",'{}');";
            setup += "INSERT INTO session_part VALUES('m" + std::to_string(i) + "','s1',0,'text',NULL," +
                     std::to_string(1000 + i) + "," + std::to_string(1000 + i) +
                     ",'{\"type\":\"text\",\"text\":\"" + payload + "\"}');";
        }
        setup += "COMMIT;";
        sql.run_sql(db, setup.c_str());

        SEPPIA_TEST_EQ(history::read_opencode(tmp.path(), filter).size(), std::size_t{40});

        std::fstream io(db, std::ios::in | std::ios::out | std::ios::binary);
        SEPPIA_TEST_CHECK(io.good());
        io.seekg(0, std::ios::end);
        const std::streamoff sz = io.tellg();
        SEPPIA_TEST_CHECK(sz >= 4096 * 8);
        std::vector<char> trash(4096, static_cast<char>(0xFF));
        io.seekp(sz - 4096, std::ios::beg);
        io.write(trash.data(), static_cast<std::streamsize>(trash.size()));
        io.close();

        SEPPIA_TEST_THROWS((void)history::read_opencode(tmp.path(), filter), std::runtime_error);
    }

    {
        seppia::test::TempDir tmp("seppia_oc_wal_and_busy");
        const auto db = tmp.child("opencode.db");
        void* writer = nullptr;
        SEPPIA_TEST_EQ(sql.open(seppia::os::path_utf8(db).c_str(), &writer, 6, nullptr), 0);
        const int rc_init = sql.exec(
            writer,
            "PRAGMA journal_mode=WAL;"
            "PRAGMA wal_autocheckpoint=0;"
            "CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, time_updated INTEGER, data TEXT);"
            "CREATE TABLE session_part(message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT, PRIMARY KEY(message_id, ordinal));"
            "INSERT INTO session_message VALUES('m1','s1','assistant',1,5000,5000,'{}');"
            "INSERT INTO session_part VALUES('m1','s1',0,'text',NULL,5000,5000,'{\"type\":\"text\",\"text\":\"live wal snippet\"}');",
            nullptr, nullptr, nullptr);
        SEPPIA_TEST_EQ(rc_init, 0);

        const std::vector<history::Snippet> wal_got = history::read_opencode(tmp.path(), filter);
        SEPPIA_TEST_EQ(wal_got.size(), std::size_t{1});
        SEPPIA_TEST_EQ(wal_got[0].text, std::string("live wal snippet"));
        sql.close(writer);
    }

    {
        seppia::test::TempDir tmp("seppia_oc_exclusive_busy");
        const auto db = tmp.child("opencode.db");
        void* writer = nullptr;
        SEPPIA_TEST_EQ(sql.open(seppia::os::path_utf8(db).c_str(), &writer, 6, nullptr), 0);
        const int rc_init = sql.exec(
            writer,
            "PRAGMA journal_mode=DELETE;"
            "CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, time_updated INTEGER, data TEXT);"
            "CREATE TABLE session_part(message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT, PRIMARY KEY(message_id, ordinal));"
            "INSERT INTO session_message VALUES('m1','s1','assistant',1,5000,5000,'{}');"
            "INSERT INTO session_part VALUES('m1','s1',0,'text',NULL,5000,5000,'{\"type\":\"text\",\"text\":\"locked row\"}');",
            nullptr, nullptr, nullptr);
        SEPPIA_TEST_EQ(rc_init, 0);

        SEPPIA_TEST_EQ(sql.exec(writer, "BEGIN EXCLUSIVE;", nullptr, nullptr, nullptr), 0);
        const auto t0 = std::chrono::steady_clock::now();
        SEPPIA_TEST_THROWS((void)history::read_opencode(tmp.path(), filter), std::runtime_error);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
        SEPPIA_TEST_CHECK(elapsed_ms < 1500);

        (void)sql.exec(writer, "ROLLBACK;", nullptr, nullptr, nullptr);
        sql.close(writer);
    }
}

void test_history_json_utf8_fs_and_overflow_torture() {
    const history::Filter filter;

    SEPPIA_TEST_CHECK(
        !history::parse_opencode_part(R"({"type":"text","synthetic":"yes","text":"x"})", filter) ||
        history::parse_opencode_part(R"({"type":"text","synthetic":"yes","text":"x"})", filter)
                ->text == "x");
    SEPPIA_TEST_CHECK(
        !history::parse_opencode_part(R"({"type":"text","synthetic":123,"text":""})", filter));
    SEPPIA_TEST_CHECK(
        !history::parse_opencode_part(R"({"type":"tool","name":42,"tool":99,"state":[]})", filter));
    SEPPIA_TEST_CHECK(!history::parse_opencode_part(R"({"type":123,"text":["a"]})", filter));

    {
        std::string deep;
        deep.reserve(512);
        for (int i = 0; i < 128; ++i) deep += "{\"a\":";
        deep += "1";
        for (int i = 0; i < 128; ++i) deep += "}";
        SEPPIA_TEST_CHECK(!history::parse_opencode_part(deep, filter));
        SEPPIA_TEST_CHECK(history::parse_claude_line(deep, filter).empty());
    }
    {
        std::string huge = R"({"type":"text","text":")";
        huge.append((std::size_t{8} << 20) + 64, 'x');
        huge += R"("})";
        SEPPIA_TEST_CHECK(!history::parse_opencode_part(huge, filter));
    }

    {
        seppia::test::TempDir tmp("seppia_utf8_hist");
        const auto utf8_root = tmp.path() / seppia::os::path_from_utf8("履歴_café_λ");
        const auto storage = utf8_root / "storage";
        seppia::test::write_text_file(
            storage / "message" / "ses_1" / "msg_bad_created.json",
            R"({"id":"msg_bad_created","role":"assistant","time":{"created":"not_a_number"}})");
        seppia::test::write_text_file(
            storage / "part" / "msg_bad_created" / "prt_1.json",
            R"({"type":"text","synthetic":"not_bool","text":"survived type mismatch"})");

        history::Filter f0;
        f0.cutoff_ms = 0;
        const std::vector<history::Snippet> got = history::read_opencode(utf8_root, f0);
        SEPPIA_TEST_EQ(got.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got[0].text, std::string("survived type mismatch"));
        SEPPIA_TEST_EQ(got[0].time_ms, int64_t{0});

        const auto claude_not_dir = tmp.child("claude_regular_file");
        seppia::test::write_text_file(claude_not_dir, "not a directory");
        SEPPIA_TEST_THROWS((void)history::read_claude(claude_not_dir, f0), std::runtime_error);

#ifndef _WIN32
        if (::geteuid() != 0) {
            const auto unreadable = tmp.child("claude_no_perm");
            std::filesystem::create_directories(unreadable);
            ::chmod(unreadable.c_str(), 0);
            bool threw = false;
            try {
                (void)history::read_claude(unreadable, f0);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            ::chmod(unreadable.c_str(), 0700);
            SEPPIA_TEST_CHECK(threw);
        }
#endif
    }

    {
        seppia::test::TempDir tmp("seppia_stale_ub");
        const auto projects = tmp.child("projects");
        const auto jsonl = projects / "proj_1" / "conv.jsonl";
        seppia::test::write_text_file(
            jsonl,
            R"({"type":"assistant","timestamp":"2026-01-01T00:00:00Z","message":{"content":[{"type":"text","text":"recent line"}]}})"
            "\n");
        for (const int64_t cutoff :
             {int64_t{-1}, int64_t{-86'400'000'000LL}, std::numeric_limits<int64_t>::min(),
              std::numeric_limits<int64_t>::max()}) {
            history::Filter extreme;
            extreme.cutoff_ms = cutoff;
            const std::vector<history::Snippet> got = history::read_claude(projects, extreme);
            if (cutoff == std::numeric_limits<int64_t>::max()) {
                SEPPIA_TEST_CHECK(got.empty());
            } else {
                SEPPIA_TEST_EQ(got.size(), std::size_t{1});
            }
        }
        SEPPIA_TEST_EQ(history::clamp_cutoff_ms(1000, std::numeric_limits<int64_t>::max()),
                       int64_t{0});
        SEPPIA_TEST_EQ(history::clamp_cutoff_ms(1000, 500), int64_t{500});
        SEPPIA_TEST_EQ(history::clamp_cutoff_ms(1000, 1000), int64_t{0});
        SEPPIA_TEST_EQ(history::clamp_cutoff_ms(-10, std::numeric_limits<int64_t>::max()),
                       std::numeric_limits<int64_t>::min());
    }
}

void test_run_suffix_build_policy_and_roundtrip() {
    seppia::test::TempDir tmp("seppia_suffix_build_e2e");
    const auto model_dir = tmp.child("model");
    seppia::test::write_text_file(model_dir / "tokenizer.json", make_minimal_byte_tokenizer_json());

    const auto existing_out = tmp.child("suffix.bin");
    const std::vector<int32_t> seed_corpus = {10, 11, 12, 13, 14, 15, 16, 17, -1};
    seppia::spec::SuffixIndex::write_corpus_file(existing_out, seed_corpus);
    const std::vector<std::byte> orig_bytes = seppia::os::read_file(existing_out);

    auto count_tmp_files = [&]() {
        int n = 0;
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
            const std::string name = seppia::os::path_utf8(entry.path().filename());
            if (name.find(".tmp") != std::string::npos) ++n;
        }
        return n;
    };

    auto assert_no_clobber = [&](const seppia::cli::SuffixBuildFlags& flags,
                                 std::string_view expected_err_substr) {
        std::ostringstream out;
        std::ostringstream err;
        const int rc = seppia::cli::run_suffix_build(flags, out, err);
        SEPPIA_TEST_EQ(rc, 1);
        SEPPIA_TEST_CHECK(err.str().find(expected_err_substr) != std::string::npos);
        SEPPIA_TEST_EQ(seppia::os::read_file(existing_out), orig_bytes);
        SEPPIA_TEST_EQ(count_tmp_files(), 0);
    };

    {
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(existing_out);
        f.inputs = {seppia::os::path_utf8(tmp.child("does_not_exist.txt"))};
        assert_no_clobber(f, "--input path not found");
    }
    {
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(existing_out);
        f.inputs = {seppia::os::path_utf8(model_dir / "tokenizer.json")};
        f.max_tokens = "0";
        assert_no_clobber(f, "--max-tokens");
    }
    {
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(existing_out);
        f.sources = {"bogus"};
        assert_no_clobber(f, "unknown source");
    }
    {
        const auto short_file = tmp.child("short.txt");
        seppia::test::write_text_file(short_file, "hi");
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(existing_out);
        f.inputs = {seppia::os::path_utf8(short_file)};
        assert_no_clobber(f, "no tokens collected");
    }
    {
        const auto xdg = tmp.child("xdg_broken");
        seppia::test::write_text_file(xdg / "opencode" / "opencode.db", "not a sqlite file");
        seppia::test::ScopedEnv set_xdg("XDG_DATA_HOME", seppia::os::path_utf8(xdg).c_str());
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(existing_out);
        f.sources = {"opencode"};
        assert_no_clobber(f, "opencode.db");
    }

    {
        const TestSqliteApi sql = TestSqliteApi::load();
        const auto xdg = tmp.child("xdg_v2");
        std::filesystem::create_directories(xdg / "opencode");
        const int64_t now = history::now_ms();
        const std::string secret = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";
        const std::string db_sql =
            "CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, time_updated INTEGER, data TEXT);"
            "CREATE TABLE session_part(message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT, PRIMARY KEY(message_id, ordinal));"
            "INSERT INTO session_message VALUES('m1','s1','assistant',1," +
            std::to_string(now) + "," + std::to_string(now) + ",'{}');"
            "INSERT INTO session_part VALUES('m1','s1',0,'text',NULL," +
            std::to_string(now) + "," + std::to_string(now) +
            ",'{\"type\":\"text\",\"text\":\"void suffix_roundtrip_fn() { return 42; } token " +
            secret + " end\"}');";
        sql.run_sql(xdg / "opencode" / "opencode.db", db_sql.c_str());

        const auto built_out = tmp.child("built_v2.bin");
        seppia::test::ScopedEnv set_xdg("XDG_DATA_HOME", seppia::os::path_utf8(xdg).c_str());
        seppia::cli::SuffixBuildFlags f;
        f.model = seppia::os::path_utf8(model_dir);
        f.out_path = seppia::os::path_utf8(built_out);
        f.sources = {"opencode"};
        f.since = "30d";
        f.max_tokens = "1M";
        f.stats = true;

        std::ostringstream out;
        std::ostringstream err;
        SEPPIA_TEST_EQ(seppia::cli::run_suffix_build(f, out, err), 0);
        SEPPIA_TEST_CHECK(err.str().empty());
        SEPPIA_TEST_CHECK(out.str().find("redactions 1") != std::string::npos);

        const seppia::spec::SuffixCorpusInfo info = seppia::spec::probe_suffix_corpus(built_out);
        SEPPIA_TEST_CHECK(info.num_tokens > 20);
        SEPPIA_TEST_CHECK(info.num_entries > 10);

        seppia::spec::SuffixIndex idx;
        idx.load_corpus(built_out);
        const std::string query_str = "void suffix_roundtrip_fn() { ";
        std::vector<int32_t> query;
        for (unsigned char c : query_str) query.push_back(static_cast<int32_t>(c));
        const seppia::spec::SuffixMatch m = idx.lookup(query);
        SEPPIA_TEST_CHECK(m.from_corpus);
        SEPPIA_TEST_CHECK(m.count >= 6);
        std::string continuation;
        for (int i = 0; i < m.count; ++i) continuation.push_back(static_cast<char>(m.tokens[i]));
        SEPPIA_TEST_CHECK(continuation.starts_with("return"));

        const std::string secret_prefix = "token sk-proj-AbCdEf";
        std::vector<int32_t> secret_q;
        for (unsigned char c : secret_prefix) secret_q.push_back(static_cast<int32_t>(c));
        const seppia::spec::SuffixMatch sm = idx.lookup(secret_q);
        SEPPIA_TEST_EQ(sm.count, 0);

        const auto empty_home = tmp.child("empty_home");
        std::filesystem::create_directories(empty_home);
        seppia::test::ScopedEnv set_home("HOME", seppia::os::path_utf8(empty_home).c_str());
#ifdef _WIN32
        seppia::test::ScopedEnv set_userprofile("USERPROFILE",
                                                seppia::os::path_utf8(empty_home).c_str());
#endif
        const auto auto_out = tmp.child("built_auto.bin");
        seppia::cli::SuffixBuildFlags fa;
        fa.model = seppia::os::path_utf8(model_dir);
        fa.out_path = seppia::os::path_utf8(auto_out);
        fa.sources = {"auto"};
        fa.since = "30d";
        fa.max_tokens = "1M";
        std::ostringstream auto_log;
        std::ostringstream auto_err;
        SEPPIA_TEST_EQ(seppia::cli::run_suffix_build(fa, auto_log, auto_err), 0);
        SEPPIA_TEST_CHECK(auto_log.str().find("claude   not found at") != std::string::npos);
        SEPPIA_TEST_CHECK(auto_log.str().find("claude   0 snippets") == std::string::npos);
    }
}

void test_doctor_probe_history_and_concurrent_tsan() {
    const TestSqliteApi sql = TestSqliteApi::load();
    seppia::test::TempDir tmp("seppia_doctor_hist");

    const auto oc_v2 = tmp.child("oc_v2");
    std::filesystem::create_directories(oc_v2);
    sql.run_sql(
        oc_v2 / "opencode.db",
        "CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, time_updated INTEGER, data TEXT);"
        "CREATE TABLE session_part(message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT, PRIMARY KEY(message_id, ordinal));"
        "INSERT INTO session_message VALUES('m1','s1','assistant',1,5000,5000,'{}');"
        "INSERT INTO session_part VALUES('m1','s1',0,'text',NULL,5000,5000,'{\"type\":\"text\",\"text\":\"concurrent read text\"}');");

    const auto oc_bad = tmp.child("oc_bad");
    std::filesystem::create_directories(oc_bad);
    seppia::test::write_text_file(oc_bad / "opencode.db", "corrupt sqlite bytes");
    write_valid_storage(oc_bad, 5000, "ignored");

    const auto claude_ok = tmp.child("claude_ok");
    seppia::test::write_text_file(
        claude_ok / "p1" / "chat.jsonl",
        R"({"type":"assistant","timestamp":"2026-01-01T00:00:00Z","message":{"content":[{"type":"text","text":"claude concurrent line"}]}})"
        "\n");

    const auto valid_corpus = tmp.child("valid.bin");
    seppia::spec::SuffixIndex::write_corpus_file(valid_corpus,
                                                 std::vector<int32_t>{1, 2, 3, 4, 5, 6, -1});
    const auto empty_corpus = tmp.child("empty_hdr.bin");
    {
        seppia::spec::SuffixCorpusHeader hdr{};
        std::ofstream f(empty_corpus, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }

    {
        const seppia::cli::doctor::HistoryReport good =
            seppia::cli::doctor::probe_history(oc_v2, claude_ok, valid_corpus);
        SEPPIA_TEST_CHECK(good.is_healthy());
        SEPPIA_TEST_EQ(good.opencode_schema, history::OpencodeSchema::db_v2);
        SEPPIA_TEST_CHECK(good.has_claude);
        SEPPIA_TEST_CHECK(good.suffix_corpus_env.ok());
        SEPPIA_TEST_CHECK(good.suffix_corpus_env.exists);
        const auto j = seppia::cli::doctor::detail::history_report_json(good);
        SEPPIA_TEST_EQ(j["opencode"]["ok"], true);
        SEPPIA_TEST_EQ(j["opencode"]["schema"], "db_v2");
        SEPPIA_TEST_CHECK(!j["opencode"].contains("error"));
    }

    {
        const seppia::cli::doctor::HistoryReport bad =
            seppia::cli::doctor::probe_history(oc_bad, claude_ok, empty_corpus);
        SEPPIA_TEST_CHECK(!bad.is_healthy());
        SEPPIA_TEST_CHECK(!bad.opencode_ok());
        SEPPIA_TEST_CHECK(!bad.opencode_error.empty());
        SEPPIA_TEST_CHECK(!bad.suffix_corpus_env.ok());
        SEPPIA_TEST_CHECK(bad.suffix_corpus_env.exists);
        SEPPIA_TEST_CHECK(!bad.suffix_corpus_env.error.empty());

        seppia::cli::doctor::Report rep{};
        rep.build = seppia::cli::doctor::BuildInfo::from(13040, true);
        rep.cuda_ok = true;
        rep.history = bad;
        SEPPIA_TEST_CHECK(rep.is_healthy());

        const std::string text = seppia::cli::doctor::detail::format_history_value(bad, " | ");
        SEPPIA_TEST_CHECK(text.find("opencode=error (") != std::string::npos);
        const auto j = seppia::cli::doctor::detail::history_report_json(bad);
        SEPPIA_TEST_EQ(j["opencode"]["ok"], false);
        SEPPIA_TEST_CHECK(j["opencode"].contains("error"));
        SEPPIA_TEST_EQ(j["suffix_corpus_env"]["ok"], false);
        SEPPIA_TEST_EQ(j["suffix_corpus_env"]["exists"], true);
    }

    {
        const auto oc_file = tmp.child("oc_regular_file");
        seppia::test::write_text_file(oc_file, "not a directory");
        const seppia::cli::doctor::HistoryReport bad_dir =
            seppia::cli::doctor::probe_history(oc_file, claude_ok);
        SEPPIA_TEST_CHECK(!bad_dir.is_healthy());
        SEPPIA_TEST_CHECK(!bad_dir.opencode_ok());
        SEPPIA_TEST_CHECK(bad_dir.opencode_error.find("not a directory") != std::string::npos);
    }

    {
        constexpr int k_threads = 8;
        constexpr int k_iters = 32;
        std::barrier gate(k_threads);
        std::atomic<int> errs{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        history::Filter f0;
        f0.cutoff_ms = 0;

        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&, t] {
                try {
                    gate.arrive_and_wait();
                    for (int iter = 0; iter < k_iters; ++iter) {
                        const int mode = (t + iter) % 4;
                        if (mode == 0) {
                            const auto s = history::read_opencode(oc_v2, f0);
                            if (s.size() != 1) errs.fetch_add(1, std::memory_order_relaxed);
                        } else if (mode == 1) {
                            const auto s = history::read_claude(claude_ok, f0);
                            if (s.size() != 1) errs.fetch_add(1, std::memory_order_relaxed);
                        } else if (mode == 2) {
                            const auto h =
                                seppia::cli::doctor::probe_history(oc_v2, claude_ok, valid_corpus);
                            if (!h.is_healthy() ||
                                h.opencode_schema != history::OpencodeSchema::db_v2) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else {
                            const auto h =
                                seppia::cli::doctor::probe_history(oc_bad, claude_ok, empty_corpus);
                            if (h.is_healthy() || h.opencode_ok() || h.suffix_corpus_env.ok()) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } catch (...) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
    }
}

void test_wide_lookup_tier1_and_tier2() {
    seppia::spec::SuffixIndex idx;

    std::vector<int32_t> stream;
    for (int i = 0; i < 8; ++i) stream.push_back(100 + i);
    for (int i = 0; i < 140; ++i) stream.push_back(1000 + i);
    stream.push_back(9999);
    for (int i = 0; i < 8; ++i) stream.push_back(100 + i);
    idx.append(0, stream);

    for (const int req_len : {16, 64, 127}) {
        std::vector<int32_t> out(static_cast<std::size_t>(req_len), -1);
        const seppia::spec::SuffixWideMatch m = idx.lookup_wide(out);
        SEPPIA_TEST_CHECK(m.is_strong());
        SEPPIA_TEST_CHECK(!m.from_corpus);
        SEPPIA_TEST_EQ(m.match_len, 8);
        SEPPIA_TEST_EQ(m.count, req_len);
        for (int i = 0; i < req_len; ++i) {
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], 1000 + i);
        }
    }

    std::vector<int32_t> oversized(200, -1);
    const seppia::spec::SuffixWideMatch clamped = idx.lookup_wide(oversized);
    SEPPIA_TEST_EQ(clamped.count, seppia::spec::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(oversized[126], 1126);
    SEPPIA_TEST_EQ(oversized[127], -1);

    seppia::test::TempDir tmp("seppia_wide_corpus");
    const auto corpus_path = tmp.child("corpus.bin");
    std::vector<int32_t> corpus;
    for (int i = 0; i < 12; ++i) corpus.push_back(200 + i);
    for (int i = 0; i < 140; ++i) corpus.push_back(5000 + i);
    seppia::spec::SuffixIndex::write_corpus_file(corpus_path, corpus);

    seppia::spec::SuffixIndex with_corpus;
    with_corpus.load_corpus(corpus_path);
    std::vector<int32_t> t1;
    for (int i = 4; i < 12; ++i) t1.push_back(200 + i);
    for (int i = 0; i < 80; ++i) t1.push_back(7000 + i);
    with_corpus.append(0, t1);

    std::vector<int32_t> q_t2;
    for (int i = 0; i < 12; ++i) q_t2.push_back(200 + i);
    std::array<int32_t, seppia::spec::k_suffix_wide_max_tokens> out_t2{};
    const seppia::spec::SuffixWideMatch m2 = with_corpus.lookup_wide(q_t2, out_t2);
    SEPPIA_TEST_CHECK(m2.is_strong());
    SEPPIA_TEST_CHECK(m2.from_corpus);
    SEPPIA_TEST_EQ(m2.match_len, 12);
    SEPPIA_TEST_EQ(m2.count, seppia::spec::k_suffix_wide_max_tokens);
    for (int i = 0; i < seppia::spec::k_suffix_wide_max_tokens; ++i) {
        SEPPIA_TEST_EQ(out_t2[static_cast<std::size_t>(i)], 5000 + i);
    }

    std::vector<int32_t> q_t1;
    q_t1.push_back(8888);
    for (int i = 4; i < 12; ++i) q_t1.push_back(200 + i);
    std::array<int32_t, 64> out_t1{};
    const seppia::spec::SuffixWideMatch m1 = with_corpus.lookup_wide(q_t1, out_t1);
    SEPPIA_TEST_CHECK(m1.is_strong());
    SEPPIA_TEST_CHECK(!m1.from_corpus);
    SEPPIA_TEST_EQ(m1.match_len, 8);
    SEPPIA_TEST_EQ(m1.count, 64);
    for (int i = 0; i < 64; ++i) {
        SEPPIA_TEST_EQ(out_t1[static_cast<std::size_t>(i)], 7000 + i);
    }
}

void test_suffix_aimd() {
    seppia::spec::SuffixAimd aimd;
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.on_round(7, 7);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.on_round(16, 12);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 32);
    aimd.on_round(32, 32);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 64);
    aimd.on_round(64, 50);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);
    aimd.on_round(127, 127);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);

    aimd.on_round(100, 60);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);

    aimd.on_round(127, 40);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 63);
    aimd.on_round(63, 10);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 31);
    aimd.on_round(31, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 15);
    aimd.on_round(15, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
    aimd.on_round(8, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);

    aimd.on_round(16, -5);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
    aimd.on_round(16, 100);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.reset();
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    SEPPIA_TEST_EQ(seppia::spec::wide_max_tokens(false, 4), seppia::spec::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(seppia::spec::wide_max_tokens(true, 4), 4);
    SEPPIA_TEST_EQ(seppia::spec::wide_max_tokens(true, 24), 24);
    SEPPIA_TEST_EQ(seppia::spec::wide_max_tokens(true, 256), seppia::spec::k_suffix_wide_max_tokens);

    seppia::spec::SuffixIndex idx;
    std::vector<int32_t> stream;
    for (int i = 0; i < 8; ++i) stream.push_back(300 + i);
    for (int i = 0; i < 80; ++i) stream.push_back(2000 + i);
    stream.push_back(9998);
    for (int i = 0; i < 8; ++i) stream.push_back(300 + i);
    idx.append(0, stream);

    aimd.on_round(16, 16);
    aimd.on_round(32, 32);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 64);

    std::array<int32_t, seppia::spec::k_suffix_wide_max_tokens> out{};
    SEPPIA_TEST_EQ(seppia::spec::lookup_wide_suffix(idx, aimd, 64, out, 0.5f), 0);
    SEPPIA_TEST_EQ(seppia::spec::lookup_wide_suffix(idx, aimd, 7, out, 0.0f), 0);
    SEPPIA_TEST_EQ(seppia::spec::lookup_wide_suffix(idx, aimd, 24, out, 0.0f), 24);
    SEPPIA_TEST_EQ(out[0], 2000);
    SEPPIA_TEST_EQ(out[23], 2023);
    SEPPIA_TEST_EQ(seppia::spec::lookup_wide_suffix(idx, aimd, seppia::spec::k_suffix_wide_max_tokens, out, 0.0f),
                   64);

    seppia::spec::SuffixIndex idx_long;
    std::vector<int32_t> long_stream;
    for (int i = 0; i < 12; ++i) long_stream.push_back(500 + i);
    for (int i = 0; i < 140; ++i) long_stream.push_back(4000 + i);
    long_stream.push_back(9997);
    for (int i = 0; i < 12; ++i) long_stream.push_back(500 + i);
    idx_long.append(0, long_stream);
    seppia::spec::SuffixAimd fresh_aimd;
    SEPPIA_TEST_EQ(
        seppia::spec::lookup_wide_suffix(idx_long, fresh_aimd, seppia::spec::k_suffix_wide_max_tokens, out, -0.7f),
        fresh_aimd.window_tokens());
    SEPPIA_TEST_EQ(
        seppia::spec::lookup_wide_suffix(idx_long, fresh_aimd, seppia::spec::k_suffix_wide_max_tokens, out, 0.5f),
        0);
    SEPPIA_TEST_EQ(
        seppia::spec::lookup_wide_suffix(idx_long, fresh_aimd, seppia::spec::k_suffix_wide_max_tokens, out, 0.0f),
        seppia::spec::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(out[0], 4000);
    SEPPIA_TEST_EQ(out[seppia::spec::k_suffix_wide_max_tokens - 1],
                   4000 + seppia::spec::k_suffix_wide_max_tokens - 1);
}

void test_bind_verify_proposal() {
    const int32_t stale_dflash_tokens[4] = {10, 20, 30, 40};
    const int32_t actual_input_tokens[4] = {91, 92, 93, 94};
    const float fake_logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const int32_t fake_count = 4;
    const int32_t fake_sparse_ids[2] = {1, 2};
    const float fake_sparse_probs[2] = {0.6f, 0.4f};

    seppia::spec::Proposal prop{};
    prop.mode = seppia::spec::Mode::distribution;
    prop.tokens_dev = stale_dflash_tokens;
    prop.logits_dev = fake_logits;
    prop.confidences_dev = fake_logits;
    prop.count_dev = &fake_count;
    prop.logits_stride_elems = 16;
    prop.max_tokens = 7;
    prop.host_count = -1;
    prop.sparse_ids_dev = fake_sparse_ids;
    prop.sparse_probs_dev = fake_sparse_probs;
    prop.sparse_stride_elems = 2;
    prop.sparse_k_elems = 2;

    const seppia::spec::Proposal host_bound =
        seppia::spec::bind_verify_proposal(prop, actual_input_tokens, 4, true);
    SEPPIA_TEST_CHECK(host_bound.mode == seppia::spec::Mode::greedy_only);
    SEPPIA_TEST_CHECK(host_bound.tokens_dev == actual_input_tokens);
    SEPPIA_TEST_EQ(host_bound.max_tokens, 4);
    SEPPIA_TEST_EQ(host_bound.host_count, 4);
    SEPPIA_TEST_CHECK(host_bound.count_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.logits_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.confidences_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.sparse_ids_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.sparse_probs_dev == nullptr);
    SEPPIA_TEST_EQ(host_bound.sparse_k_elems, 0);
    SEPPIA_TEST_CHECK(host_bound.tree_spec_dev == nullptr);

    const seppia::spec::Proposal dev_bound =
        seppia::spec::bind_verify_proposal(prop, actual_input_tokens, 3, false);
    SEPPIA_TEST_CHECK(dev_bound.mode == seppia::spec::Mode::distribution);
    SEPPIA_TEST_CHECK(dev_bound.tokens_dev == actual_input_tokens);
    SEPPIA_TEST_EQ(dev_bound.max_tokens, 3);
    SEPPIA_TEST_EQ(dev_bound.host_count, 3);
    SEPPIA_TEST_CHECK(dev_bound.count_dev == nullptr);
    SEPPIA_TEST_CHECK(dev_bound.logits_dev == fake_logits);
    SEPPIA_TEST_CHECK(dev_bound.sparse_ids_dev == fake_sparse_ids);
    SEPPIA_TEST_CHECK(dev_bound.sparse_probs_dev == fake_sparse_probs);
}

void test_suffix_slot_forced_close_alignment() {
    seppia::spec::SuffixSlotPool pool;
    pool.init(4);

    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    pool.observe_slot(1, 0, prompt);
    SEPPIA_TEST_EQ(pool.slot(1).size(), std::size_t{10});

    const std::vector<int32_t> gen_step = {110};
    pool.observe_slot(1, 10, gen_step);
    SEPPIA_TEST_EQ(pool.slot(1).size(), std::size_t{11});

    const std::vector<int32_t> forced_re_prefill = {110, 200, 201, 202, 203};
    pool.observe_slot(1, 10, forced_re_prefill);
    SEPPIA_TEST_EQ(pool.slot(1).size(), std::size_t{15});

    const std::vector<int32_t> post_close = {10, 20, 30, 40, 50};
    pool.observe_slot(1, 15, post_close);
    SEPPIA_TEST_EQ(pool.slot(1).size(), std::size_t{20});

    const std::vector<int32_t> query = {10, 20, 30, 40, 50};
    const seppia::spec::SuffixMatch m = pool.slot(1).lookup(query);
    SEPPIA_TEST_CHECK(m.count >= 4);
    SEPPIA_TEST_EQ(m.tokens[0], 60);
    SEPPIA_TEST_EQ(m.tokens[1], 70);
    SEPPIA_TEST_EQ(m.tokens[2], 80);
    SEPPIA_TEST_EQ(m.tokens[3], 90);
}

void test_dflash2_tree_suffix_plan() {
    using namespace seppia::spec::dflash2;
    constexpr int32_t k_mask = 99999;
    constexpr int k_vocab = 100000;
    constexpr int k_hint_cap = k_max_suffix_hint_tokens;

    auto make_long_history = [&](int match_len, int cont_len) {
        seppia::spec::SuffixIndex idx;
        std::vector<int32_t> stream;
        stream.reserve(4300);
        for (int i = 0; i < match_len; ++i) stream.push_back(500 + i);
        for (int i = 0; i < cont_len; ++i) stream.push_back(7000 + i);
        for (int i = 0; i < 4096; ++i) stream.push_back(20000 + (i % 15000));
        for (int i = 0; i < match_len; ++i) stream.push_back(500 + i);
        idx.append(0, stream);
        return idx;
    };

    std::array<int32_t, seppia::spec::k_suffix_wide_max_tokens> probe{};

    {
        const seppia::spec::SuffixIndex idx = make_long_history(5, 24);
        const TreeSuffixPlan p =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p.wide_tokens, 0);
        SEPPIA_TEST_EQ(p.hint.match_len, 0);
        SEPPIA_TEST_EQ(p.hint.count, 0);
    }

    for (const int ml : {6, 8, 11}) {
        const seppia::spec::SuffixIndex idx = make_long_history(ml, 24);
        const TreeSuffixPlan p =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p.wide_tokens, 0);
        SEPPIA_TEST_EQ(p.hint.match_len, ml);
        SEPPIA_TEST_EQ(p.hint.count, k_hint_cap);
        for (int i = 0; i < k_hint_cap; ++i) {
            SEPPIA_TEST_EQ(p.hint.tokens[i], 7000 + i);
        }

        const TreeSuffixPlan streak =
            plan_tree_suffix(idx, 16, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(streak.wide_tokens, 15);
        SEPPIA_TEST_EQ(streak.hint.count, 0);
    }

    {
        const seppia::spec::SuffixIndex idx = make_long_history(12, 24);
        const TreeSuffixPlan p =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_CHECK(p.wide_tokens >= 15);
        SEPPIA_TEST_EQ(p.hint.count, 0);
        SEPPIA_TEST_EQ(probe[0], 7000);
        SEPPIA_TEST_EQ(probe[7], 7007);
    }

    {
        seppia::spec::SuffixIndex idx64;
        std::vector<int32_t> stream64;
        for (int i = 0; i < 12; ++i) stream64.push_back(500 + i);
        for (int i = 0; i < 36; ++i) stream64.push_back(7000 + i);
        for (int i = 0; i < 12; ++i) stream64.push_back(500 + i);
        idx64.append(0, stream64);

        const TreeSuffixPlan p64 =
            plan_tree_suffix(idx64, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p64.wide_tokens, 63);
        SEPPIA_TEST_EQ(p64.hint.count, 0);
        SEPPIA_TEST_EQ(probe[0], 7000);
        SEPPIA_TEST_EQ(probe[35], 7035);

        const TreeSuffixPlan p64_cap32 =
            plan_tree_suffix(idx64, 8, 31, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p64_cap32.wide_tokens, 31);

        const seppia::spec::SuffixIndex idx128 = make_long_history(12, 130);
        const TreeSuffixPlan p128 =
            plan_tree_suffix(idx128, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p128.wide_tokens, 127);
        SEPPIA_TEST_EQ(p128.hint.count, 0);
        SEPPIA_TEST_EQ(probe[0], 7000);
        SEPPIA_TEST_EQ(probe[126], 7126);

        const TreeSuffixPlan p128_cap64 =
            plan_tree_suffix(idx128, 8, 63, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p128_cap64.wide_tokens, 63);

        const TreeSuffixPlan p128_cap32 =
            plan_tree_suffix(idx128, 8, 31, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p128_cap32.wide_tokens, 31);

        const TreeSuffixPlan p128_no_jump =
            plan_tree_suffix(idx128, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask,
                             k_vocab, false);
        SEPPIA_TEST_EQ(p128_no_jump.wide_tokens, 15);
    }

    {
        seppia::test::TempDir tmp("seppia_df2_tree_short_cont");
        const auto corpus_path = tmp.child("short.bin");
        std::vector<int32_t> corpus;
        for (int i = 0; i < 12; ++i) corpus.push_back(600 + i);
        for (int i = 0; i < 5; ++i) corpus.push_back(8100 + i);
        corpus.push_back(-1);
        seppia::spec::SuffixIndex::write_corpus_file(corpus_path, corpus);

        seppia::spec::SuffixIndex idx;
        idx.load_corpus(corpus_path);
        std::vector<int32_t> q12(corpus.begin(), corpus.begin() + 12);
        idx.append(0, q12);
        const TreeSuffixPlan p =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(p.wide_tokens, 0);
        SEPPIA_TEST_EQ(p.hint.match_len, 12);
        SEPPIA_TEST_EQ(p.hint.count, 5);
        for (int i = 0; i < 5; ++i) SEPPIA_TEST_EQ(p.hint.tokens[i], 8100 + i);
    }

    {
        const seppia::spec::SuffixIndex idx = make_long_history(9, 24);
        const TreeSuffixPlan capped = plan_tree_suffix(idx, 8, 7, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(capped.wide_tokens, 0);
        SEPPIA_TEST_EQ(capped.hint.match_len, 9);
        SEPPIA_TEST_EQ(capped.hint.count, k_hint_cap);
        for (int i = 0; i < k_hint_cap; ++i) SEPPIA_TEST_EQ(capped.hint.tokens[i], 7000 + i);

        const TreeSuffixPlan oob_clamped =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, 7002);
        SEPPIA_TEST_EQ(oob_clamped.wide_tokens, 0);
        SEPPIA_TEST_EQ(oob_clamped.hint.tokens[0], 7000);
        SEPPIA_TEST_EQ(oob_clamped.hint.tokens[1], 7001);
        SEPPIA_TEST_EQ(oob_clamped.hint.tokens[2], k_mask);
    }

    {
        seppia::test::TempDir tmp("seppia_df2_tree_corpus");
        const auto corpus_path = tmp.child("corpus.bin");
        std::vector<int32_t> corpus;
        for (int i = 0; i < 12; ++i) corpus.push_back(900 + i);
        for (int i = 0; i < 24; ++i) corpus.push_back(9100 + i);
        seppia::spec::SuffixIndex::write_corpus_file(corpus_path, corpus);

        seppia::spec::SuffixIndex idx;
        idx.load_corpus(corpus_path);
        std::vector<int32_t> q10(corpus.begin() + 2, corpus.begin() + 12);
        idx.append(0, q10);
        const TreeSuffixPlan c10 =
            plan_tree_suffix(idx, 16, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_EQ(c10.wide_tokens, 0);
        SEPPIA_TEST_EQ(c10.hint.match_len, 10);
        SEPPIA_TEST_EQ(c10.hint.count, k_hint_cap);
        SEPPIA_TEST_EQ(c10.hint.tokens[0], 9100);

        idx.reset();
        std::vector<int32_t> q12(corpus.begin(), corpus.begin() + 12);
        idx.append(0, q12);
        const TreeSuffixPlan c12 =
            plan_tree_suffix(idx, 8, seppia::spec::k_suffix_wide_max_tokens, probe, k_mask, k_vocab);
        SEPPIA_TEST_CHECK(c12.wide_tokens >= 15);
        SEPPIA_TEST_EQ(c12.hint.count, 0);
        SEPPIA_TEST_EQ(probe[0], 9100);
    }
}

void test_consensus_suffix_tier0_tier1_tier2() {
    {
        seppia::spec::SuffixIndex idx;
        const std::vector<int32_t> json_stream = {
            10, 100, 200, 300, 400, 401, 402, 1001,
            20, 100, 200, 300, 400, 401, 402, 1002,
            30, 100, 200, 300, 400, 401, 402, 1003,
            40, 200, 300,
        };
        idx.append(0, json_stream);
        const seppia::spec::SuffixMatch m2 = idx.lookup(7);
        SEPPIA_TEST_CHECK(m2.is_consensus_short());
        SEPPIA_TEST_CHECK(m2.is_unanimous());
        SEPPIA_TEST_EQ(m2.match_len, 2);
        SEPPIA_TEST_EQ(m2.total_ties, 3);
        SEPPIA_TEST_EQ(m2.support, 3);
        SEPPIA_TEST_EQ(m2.count, 3);
        SEPPIA_TEST_EQ(m2.tokens[0], 400);
        SEPPIA_TEST_EQ(m2.tokens[1], 401);
        SEPPIA_TEST_EQ(m2.tokens[2], 402);

        const std::vector<int32_t> delim_stream = {
            500, 600, 601, 602, 2001,
            500, 600, 601, 602, 2002,
            500, 600, 601, 602, 2003,
            500, 600, 601, 602, 2004,
            999, 500,
        };
        seppia::spec::SuffixIndex idx1;
        idx1.append(0, delim_stream);
        const seppia::spec::SuffixMatch m1 = idx1.lookup(7);
        SEPPIA_TEST_CHECK(m1.is_consensus_short());
        SEPPIA_TEST_CHECK(m1.is_unanimous());
        SEPPIA_TEST_EQ(m1.match_len, 1);
        SEPPIA_TEST_EQ(m1.total_ties, 4);
        SEPPIA_TEST_EQ(m1.support, 4);
        SEPPIA_TEST_EQ(m1.count, 3);
        SEPPIA_TEST_EQ(m1.tokens[0], 600);
        SEPPIA_TEST_EQ(m1.tokens[1], 601);
        SEPPIA_TEST_EQ(m1.tokens[2], 602);
    }

    {
        seppia::spec::SuffixIndex prose;
        const std::vector<int32_t> varied = {
            1, 200, 300, 701, 2, 200, 300, 702, 3, 200, 300, 701, 4, 200, 300, 703, 5, 200, 300,
        };
        prose.append(0, varied);
        const seppia::spec::SuffixMatch m = prose.lookup(7);
        SEPPIA_TEST_CHECK(!m.is_consensus_short());
        SEPPIA_TEST_CHECK(!m.is_unanimous());
        SEPPIA_TEST_EQ(m.count, 0);
    }

    {
        seppia::spec::SuffixIndex idx;
        const std::vector<int32_t> base = {
            11, 22, 33, 44, 55, 66, 77,
            12, 22, 33, 44, 55, 66, 77,
            13, 22, 33, 44, 55, 66, 77,
            99, 22,
        };
        idx.append(0, base);
        const std::size_t orig_sz = idx.size();
        const std::array<int32_t, 2> neural_draft = {33, 44};
        const seppia::spec::SuffixMatch ext = idx.lookup_with_extra(neural_draft, 4, true);
        SEPPIA_TEST_EQ(idx.size(), orig_sz);
        SEPPIA_TEST_EQ(ext.match_len, 3);
        SEPPIA_TEST_CHECK(ext.is_unanimous());
        SEPPIA_TEST_EQ(ext.total_ties, 3);
        SEPPIA_TEST_EQ(ext.count, 3);
        SEPPIA_TEST_EQ(ext.tokens[0], 55);
        SEPPIA_TEST_EQ(ext.tokens[1], 66);
        SEPPIA_TEST_EQ(ext.tokens[2], 77);
    }

    {
        seppia::spec::SuffixSlotPool pool;
        SEPPIA_TEST_EQ(pool.init(4), 4);
        const std::vector<int32_t> pat = {
            10, 200, 300, 400, 401, 402, 1001,
            20, 200, 300, 400, 401, 402, 1002,
            30, 200, 300, 400, 401, 402, 1003,
            40, 200, 300,
        };
        pool.observe_slot(1, 0, pat);
        const seppia::spec::ProposeSlot req{
            .slot_id = 1, .anchor_token_id = 300, .token_pos = 24, .max_draft_tokens = 4};
        std::array<int32_t, 4> toks{};
        std::array<float, 4> confs{};
        std::array<int32_t, 1> cnt{};
        pool.propose_slots(std::span<const seppia::spec::ProposeSlot>(&req, 1), toks, confs, cnt, 4);
        SEPPIA_TEST_EQ(cnt[0], 3);
        SEPPIA_TEST_EQ(toks[0], 400);
        SEPPIA_TEST_EQ(toks[1], 401);
        SEPPIA_TEST_EQ(toks[2], 402);
        SEPPIA_TEST_CHECK(confs[0] >= 0.90f);

        const std::vector<int32_t> ext_base = {
            11, 22, 33, 44, 55, 66, 77,
            12, 22, 33, 44, 55, 66, 77,
            13, 22, 33, 44, 55, 66, 77,
            99, 22,
        };
        pool.observe_slot(2, 0, ext_base);
        const std::array<int32_t, 2> nd = {33, 44};
        std::array<int32_t, 4> etoks{};
        std::array<float, 4> econfs{};
        const int added = pool.extend_slot(2, nd, etoks, econfs);
        SEPPIA_TEST_EQ(added, 3);
        SEPPIA_TEST_EQ(etoks[0], 55);
        SEPPIA_TEST_EQ(etoks[1], 66);
        SEPPIA_TEST_EQ(etoks[2], 77);
        SEPPIA_TEST_CHECK(econfs[0] >= 0.90f);
    }

    {
        seppia::spec::SuffixIndex shared_idx;
        const std::vector<int32_t> base = {
            11, 22, 33, 44, 55, 66, 77,
            12, 22, 33, 44, 55, 66, 77,
            13, 22, 33, 44, 55, 66, 77,
            99, 22,
        };
        shared_idx.append(0, base);
        constexpr int k_threads = 8;
        std::barrier sync_point(k_threads);
        std::mutex err_mu;
        std::exception_ptr err;
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&]() {
                sync_point.arrive_and_wait();
                try {
                    const std::array<int32_t, 2> nd = {33, 44};
                    for (int r = 0; r < 64; ++r) {
                        const seppia::spec::SuffixMatch ext = shared_idx.lookup_with_extra(nd, 4, true);
                        SEPPIA_TEST_EQ(ext.count, 3);
                        SEPPIA_TEST_EQ(ext.tokens[0], 55);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
            });
        }
        for (auto& th : threads) th.join();
        if (err) std::rethrow_exception(err);
    }

    {
        seppia::test::TempDir tmp("seppia_suffix_interior_sa");
        const auto bin_path = tmp.child("valid.bin");
        const auto corrupt_path = tmp.child("interior_sa_oob.bin");
        std::vector<int32_t> corpus;
        for (int i = 0; i < 64; ++i) corpus.push_back(10 + (i % 17));
        seppia::spec::SuffixIndex::write_corpus_file(bin_path, corpus);

        std::ifstream in(bin_path, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        seppia::spec::SuffixCorpusHeader hdr{};
        SEPPIA_TEST_CHECK(bytes.size() >= sizeof(hdr));
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        SEPPIA_TEST_CHECK(hdr.num_entries >= 4);
        const std::size_t mid_idx = hdr.num_entries / 2;
        const std::size_t sa_pos =
            static_cast<std::size_t>(hdr.sa_offset) + mid_idx * sizeof(uint32_t);
        SEPPIA_TEST_CHECK(sa_pos + sizeof(uint32_t) <= bytes.size());
        const uint32_t oob_val = static_cast<uint32_t>(hdr.num_tokens + 7u);
        std::memcpy(bytes.data() + sa_pos, &oob_val, sizeof(oob_val));
        {
            std::ofstream out(corrupt_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        seppia::spec::SuffixIndex bad_idx;
        SEPPIA_TEST_THROWS(bad_idx.load_corpus(corrupt_path), std::runtime_error);
    }

    {
        seppia::test::TempDir vtmp("seppia_suffix_vocab_bound");
        const auto vbin = vtmp.child("vocab.bin");
        const std::vector<int32_t> vcorpus = {
            11, 12, 13, 14, 99, 98, -1,
            11, 12, 13, 14, 99, 98, -1,
        };
        seppia::spec::SuffixIndex::write_corpus_file(vbin, vcorpus);
        seppia::spec::SuffixIndex vocab_checked;
        SEPPIA_TEST_THROWS(vocab_checked.load_corpus(vbin, 50), std::runtime_error);
        vocab_checked.load_corpus(vbin, 200);
        SEPPIA_TEST_CHECK(vocab_checked.has_corpus());

        const std::vector<int32_t> oob_stream = {
            10, 20, 30, 500, 501,
            1,  10, 20, 30,
        };
        vocab_checked.append(0, oob_stream);
        const seppia::spec::SuffixMatch m_filtered = vocab_checked.lookup();
        SEPPIA_TEST_EQ(m_filtered.count, 0);
    }

    {
        seppia::spec::SuffixSlotPool pool;
        SEPPIA_TEST_EQ(pool.init(8), 8);
        const std::vector<int32_t> seed_seq = {
            10, 200, 300, 400, 401, 402, 1001,
            20, 200, 300, 400, 401, 402, 1002,
            30, 200, 300, 400, 401, 402, 1003,
            40, 200, 300,
        };
        for (int s = 0; s < 8; ++s) pool.observe_slot(s, 0, seed_seq);

        constexpr int k_threads = 8;
        std::barrier gate(k_threads);
        std::atomic<int> errs{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&, t] {
                try {
                    gate.arrive_and_wait();
                    for (int iter = 0; iter < 40; ++iter) {
                        if (t == 0 && (iter % 4) == 0) {
                            pool.reset_slot(0);
                            pool.observe_slot(0, 0, seed_seq);
                        } else {
                            const seppia::spec::ProposeSlot req{
                                .slot_id = t,
                                .anchor_token_id = 300,
                                .token_pos = 24,
                                .max_draft_tokens = 4,
                            };
                            std::array<int32_t, 4> toks{};
                            std::array<float, 4> confs{};
                            std::array<int32_t, 1> cnt{};
                            pool.propose_slots(std::span<const seppia::spec::ProposeSlot>(&req, 1), toks,
                                               confs, cnt, 4);
                            if (cnt[0] < 0 || cnt[0] > 4) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } catch (...) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
    }
}

void test_suffix_retain_slot_prefix_drops_tail() {
    seppia::spec::SuffixSlotPool pool(seppia::spec::k_suffix_placeholder_sentinel, 1024);
    SEPPIA_TEST_EQ(pool.init(2), 2);
    const std::array<int32_t, 16> req1 = {
        10, 20, 30, 40, 50, 60, 70, 80,
        101, 102, 103, 104, 105, 106, 107, 108,
    };
    pool.observe_slot(0, 0, req1);
    pool.retain_slot_prefix(0, 8);
    SEPPIA_TEST_EQ(pool.slot(0).size(), std::size_t{8});

    const std::array<int32_t, 3> req2_probe_tail = {101, 102, 103};
    pool.observe_slot(0, 8, req2_probe_tail);
    const seppia::spec::ProposeSlot req{
        .slot_id = 0,
        .anchor_token_id = 103,
        .token_pos = 11,
        .max_draft_tokens = 4,
    };
    std::array<int32_t, 4> toks{};
    std::array<float, 4> confs{};
    std::array<int32_t, 1> cnt{-1};
    pool.propose_slots(std::span<const seppia::spec::ProposeSlot>(&req, 1), toks, confs, cnt, 4);
    SEPPIA_TEST_EQ(cnt[0], 0);

    const std::array<int32_t, 3> req2_probe_prefix = {20, 30, 40};
    pool.observe_slot(0, 11, req2_probe_prefix);
    const seppia::spec::ProposeSlot req_pfx{
        .slot_id = 0,
        .anchor_token_id = 40,
        .token_pos = 14,
        .max_draft_tokens = 4,
    };
    pool.propose_slots(std::span<const seppia::spec::ProposeSlot>(&req_pfx, 1), toks, confs, cnt, 4);
    SEPPIA_TEST_CHECK(cnt[0] >= 3);
    SEPPIA_TEST_EQ(toks[0], 50);
    SEPPIA_TEST_EQ(toks[1], 60);
    SEPPIA_TEST_EQ(toks[2], 70);
}

}  // namespace

int main() {
    return seppia::test::run("draft_suffix", [] {
        test_tier1_longest_and_freq();
        test_tier2_mmap_and_validation();
        test_consensus_suffix_tier0_tier1_tier2();
        test_wide_lookup_tier1_and_tier2();
        test_suffix_aimd();
        test_bind_verify_proposal();
        test_suffix_slot_forced_close_alignment();
        test_tree_graft_topology();
        test_dflash2_tree_suffix_plan();
        test_lookup_latency_budget();
        test_suffix_128k_append_lookup_budget();
        test_suffix_retain_slot_prefix_drops_tail();
        test_history_scrub();
        test_history_parsers();
        test_history_claude_line();
        test_history_opencode_part();
        test_history_opencode_storage();
        test_history_opencode_db();
        test_history_opencode_zero_silent_fallback();
        test_history_opencode_multipage_corrupt_and_wal_lock();
        test_history_json_utf8_fs_and_overflow_torture();
        test_run_suffix_build_policy_and_roundtrip();
        test_doctor_probe_history_and_concurrent_tsan();
    });
}
