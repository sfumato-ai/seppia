#include "models/common/suffix.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "test_support.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {

namespace draft = seppia::draft;
namespace kd = seppia::kernels::draft;

kd::TreeProposal make_linear_tree(int32_t anchor, const int32_t (&toks)[kd::k_gamma], int m) {
    kd::TreeProposal tp{};
    tp.tokens[0] = anchor;
    tp.mask[0] = 1u;
    tp.pos_delta[0] = 0;
    tp.parent[0] = -1;
    tp.reach_prob[0] = 1.0f;
    for (int i = 0; i < kd::k_gamma; ++i) {
        tp.tokens[i + 1] = toks[i];
        tp.mask[i + 1] = static_cast<uint8_t>((1u << (i + 2)) - 1u);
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
    SEPPIA_TEST_EQ(tp.mask[0], uint8_t{1u});
    bool linear = true;
    for (int i = 1; i < tp.selected_m; ++i) {
        const int p = tp.parent[i];
        SEPPIA_TEST_CHECK(p >= 0 && p < i);
        SEPPIA_TEST_EQ(tp.pos_delta[i], static_cast<int8_t>(tp.pos_delta[p] + 1));
        SEPPIA_TEST_EQ(tp.mask[i], static_cast<uint8_t>(tp.mask[p] | (1u << i)));
        if (p != i - 1) linear = false;
        for (int j = 1; j < i; ++j) {
            if (tp.parent[j] == p) SEPPIA_TEST_CHECK(tp.tokens[j] != tp.tokens[i]);
        }
    }
    SEPPIA_TEST_EQ(tp.is_tree, linear ? 0 : 1);
}

void test_tier1_longest_and_freq() {
    draft::SuffixIndex idx;
    const std::vector<int32_t> stream = {
        10, 20, 30, 99, 98,
        1,  10, 20, 30, 77, 78,
        2,  10, 20, 30, 77, 78,
        3,  50, 10, 20, 30, 66, 65, 64, 63,
        4,  50, 10, 20, 30,
    };
    idx.append(0, stream);
    const draft::SuffixMatch longest = idx.lookup();
    SEPPIA_TEST_EQ(longest.match_len, 4);
    SEPPIA_TEST_CHECK(!longest.from_corpus);
    SEPPIA_TEST_CHECK(longest.count >= 4);
    SEPPIA_TEST_EQ(longest.tokens[0], 66);
    SEPPIA_TEST_EQ(longest.tokens[1], 65);
    SEPPIA_TEST_EQ(longest.tokens[2], 64);
    SEPPIA_TEST_EQ(longest.tokens[3], 63);

    const std::vector<int32_t> q_freq = {999, 10, 20, 30};
    const draft::SuffixMatch freq = idx.lookup(q_freq);
    SEPPIA_TEST_EQ(freq.match_len, 3);
    SEPPIA_TEST_EQ(freq.tokens[0], 77);
    SEPPIA_TEST_EQ(freq.tokens[1], 78);
    SEPPIA_TEST_EQ(freq.support, 2);
    SEPPIA_TEST_EQ(freq.total_ties, 4);
    SEPPIA_TEST_CHECK(!freq.is_strong());
    SEPPIA_TEST_CHECK(freq.is_d1_candidate(2));

    draft::SuffixMatch split_tie{};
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
    const draft::SuffixMatch after_ckpt = idx.lookup();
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
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "seppia_test_suffix_r7";
    fs::create_directories(dir);
    const fs::path bin_path = dir / "corpus.bin";
    const fs::path bad_path = dir / "bad.bin";

    std::vector<int32_t> corpus = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 99, 98, -1,
        50, 51, 52, 53, -1, 60, 61, 62, 63,
    };
    draft::SuffixIndex::build_corpus_file(bin_path, corpus);

    {
        draft::SuffixIndex idx;
        idx.load_corpus(bin_path);
        SEPPIA_TEST_CHECK(idx.has_corpus());
        SEPPIA_TEST_CHECK(idx.corpus_fingerprint() != 0);

        const std::vector<int32_t> q = {11, 12, 13, 14, 15, 16, 17, 18};
        const draft::SuffixMatch m2 = idx.lookup(q);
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
        const draft::SuffixMatch t1_pref = idx.lookup(q);
        SEPPIA_TEST_CHECK(!t1_pref.from_corpus);
        SEPPIA_TEST_EQ(t1_pref.match_len, 7);
        SEPPIA_TEST_EQ(t1_pref.tokens[0], 700);

        idx.reset();
        idx.append(0, std::vector<int32_t>{14, 15, 16, 17, 18, 700, 701});
        const draft::SuffixMatch t2_wins = idx.lookup(q);
        SEPPIA_TEST_CHECK(t2_wins.from_corpus);
        SEPPIA_TEST_EQ(t2_wins.match_len, 8);
        SEPPIA_TEST_EQ(t2_wins.tokens[0], 19);

        auto write_bytes = [&](const std::vector<uint8_t>& bytes) {
            std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        };
        write_bytes({1, 2, 3});
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        draft::SuffixCorpusHeader bad_hdr{};
        bad_hdr.magic[0] = 'X';
        std::vector<uint8_t> raw(sizeof(bad_hdr));
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.endian_tag = 0x04030201u;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.version = 99;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.num_tokens = 100;
        bad_hdr.num_entries = 50;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.sa_offset = 0;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.max_depth = 2;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        bad_hdr = draft::SuffixCorpusHeader{};
        bad_hdr.max_depth = static_cast<uint32_t>(draft::k_suffix_max_match) + 1;
        std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
        write_bytes(raw);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

        {
            std::vector<uint8_t> overlap(sizeof(draft::SuffixCorpusHeader) + 16, 0);
            draft::SuffixCorpusHeader oh{};
            oh.num_tokens = 4;
            oh.num_entries = 2;
            oh.tokens_offset = sizeof(draft::SuffixCorpusHeader);
            oh.sa_offset = sizeof(draft::SuffixCorpusHeader) + 4;
            std::memcpy(overlap.data(), &oh, sizeof(oh));
            write_bytes(overlap);
            SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);
        }

        {
            std::ifstream in(bin_path, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                       std::istreambuf_iterator<char>());
            draft::SuffixCorpusHeader ch{};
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

            draft::SuffixIndex corrupt_idx;
            corrupt_idx.load_corpus(bad_path);
            const draft::SuffixMatch m_safe = corrupt_idx.lookup(q);
            SEPPIA_TEST_CHECK(m_safe.count > 0);
        }
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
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
    draft::SuffixIndex idx;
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

}  // namespace

int main() {
    return seppia::test::run("draft_suffix", [] {
        test_tier1_longest_and_freq();
        test_tier2_mmap_and_validation();
        test_tree_graft_topology();
        test_lookup_latency_budget();
    });
}
