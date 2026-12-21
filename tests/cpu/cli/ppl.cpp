#include "cli/ppl_eval.h"
#include "test_support.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia::cli::ppl_eval;

void test_kahan_and_nll() {
    KahanSum ks;
    ks.add(1.0e12);
    for (int i = 0; i < 10000; ++i) ks.add(1.0e-3);
    ks.add(-1.0e12);
    SEPPIA_TEST_NEAR(ks.sum, 10.0, 1e-6);

    const std::vector<float> uniform{2.0f, 2.0f, 2.0f, 2.0f};
    SEPPIA_TEST_NEAR(cross_entropy_nll(uniform, 0), std::log(4.0), 1e-12);
    SEPPIA_TEST_NEAR(cross_entropy_nll(uniform, 3), std::log(4.0), 1e-12);

    const std::vector<float> shifted{1000.0f, 1001.0f, 999.0f};
    const std::vector<float> base{0.0f, 1.0f, -1.0f};
    SEPPIA_TEST_NEAR(cross_entropy_nll(shifted, 1), cross_entropy_nll(base, 1), 1e-12);

    SEPPIA_TEST_THROWS(cross_entropy_nll(uniform, -1), std::out_of_range);
    SEPPIA_TEST_THROWS(cross_entropy_nll(uniform, 4), std::out_of_range);
    const std::vector<float> has_nan{0.0f, std::numeric_limits<float>::quiet_NaN()};
    SEPPIA_TEST_THROWS(cross_entropy_nll(has_nan, 0), std::runtime_error);
    const std::vector<float> has_inf{0.0f, std::numeric_limits<float>::infinity()};
    SEPPIA_TEST_THROWS(cross_entropy_nll(has_inf, 0), std::runtime_error);
}

void test_csv_and_digest() {
    const auto parts = split_csv(" code , , math\t,tools ");
    SEPPIA_TEST_EQ(parts.size(), std::size_t{3});
    SEPPIA_TEST_EQ(parts[0], std::string("code"));
    SEPPIA_TEST_EQ(parts[1], std::string("math"));
    SEPPIA_TEST_EQ(parts[2], std::string("tools"));

    SEPPIA_TEST_CHECK(domain_selected("anything", {}));
    SEPPIA_TEST_CHECK(domain_selected("tools_json", parts));
    SEPPIA_TEST_CHECK(!domain_selected("prose", parts));

    const std::vector<int32_t> a{1, 2, 3, 4};
    const std::vector<int32_t> b{1, 2, 4, 3};
    const std::string ha = format_hex64(digest_tokens(a));
    const std::string hb = format_hex64(digest_tokens(b));
    SEPPIA_TEST_EQ(ha.size(), std::size_t{16});
    SEPPIA_TEST_EQ(ha, format_hex64(digest_tokens(a)));
    SEPPIA_TEST_CHECK(ha != hb);
}

void test_corpus_loading() {
    const nlohmann::json arr = nlohmann::json::parse(R"([
        "plain string doc",
        {"id": 7, "domain": "code", "token_ids": [10, 20, 30], "eval_start": 2},
        {"name": "named", "domain": "math", "text": "2+2=4", "eval_start": 0}
    ])");
    const auto docs = parse_json_docs(arr);
    SEPPIA_TEST_EQ(docs.size(), std::size_t{3});
    SEPPIA_TEST_EQ(docs[0].id, std::string("0"));
    SEPPIA_TEST_EQ(docs[0].text, std::string("plain string doc"));
    SEPPIA_TEST_EQ(docs[1].id, std::string("7"));
    SEPPIA_TEST_EQ(docs[1].domain, std::string("code"));
    SEPPIA_TEST_CHECK(docs[1].has_token_ids);
    SEPPIA_TEST_EQ(docs[1].eval_start, std::size_t{2});
    SEPPIA_TEST_EQ(docs[2].id, std::string("named"));
    SEPPIA_TEST_EQ(docs[2].eval_start, std::size_t{1});

    const auto wrapped = parse_json_docs(nlohmann::json::parse(R"({"documents": ["a"]})"));
    SEPPIA_TEST_EQ(wrapped.size(), std::size_t{1});
    SEPPIA_TEST_THROWS(parse_json_docs(nlohmann::json::parse(R"({"wrong": []})")),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(parse_json_docs(nlohmann::json::parse(R"([{"domain": "x"}])")),
                       std::runtime_error);

    const seppia::test::TempDir tmp("cli_ppl");
    const auto txt_path = tmp.path() / "sample.txt";
    {
        std::ofstream out(txt_path, std::ios::binary);
        out << "hello world";
    }
    const auto txt_docs = load_corpus(txt_path);
    SEPPIA_TEST_EQ(txt_docs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(txt_docs[0].text, std::string("hello world"));

    const auto json_path = tmp.path() / "corpus.json";
    {
        std::ofstream out(json_path, std::ios::binary);
        out << R"({"items": [{"domain": "prose", "text": "abc"}]})";
    }
    const auto json_docs = load_corpus(json_path);
    SEPPIA_TEST_EQ(json_docs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(json_docs[0].domain, std::string("prose"));

    const auto cfg_txt_path = tmp.path() / "config.txt";
    {
        std::ofstream out(cfg_txt_path, std::ios::binary);
        out << R"({"host":"localhost"})";
    }
    const auto cfg_txt_docs = load_corpus(cfg_txt_path);
    SEPPIA_TEST_EQ(cfg_txt_docs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(cfg_txt_docs[0].text, std::string(R"({"host":"localhost"})"));
}

void test_plan_spans() {
    const auto sliding = plan_spans(10, 1, WindowPlan{4, 2, 0, 0, 0});
    SEPPIA_TEST_EQ(sliding.size(), std::size_t{4});
    SEPPIA_TEST_EQ(sliding[0].win_start, std::size_t{0});
    SEPPIA_TEST_EQ(sliding[0].start_t, std::size_t{1});
    SEPPIA_TEST_EQ(sliding[0].win_end, std::size_t{4});
    SEPPIA_TEST_EQ(sliding[1].win_start, std::size_t{2});
    SEPPIA_TEST_EQ(sliding[1].start_t, std::size_t{4});
    SEPPIA_TEST_EQ(sliding[1].win_end, std::size_t{6});
    SEPPIA_TEST_EQ(sliding[3].win_end, std::size_t{10});
    for (const auto& sp : sliding) {
        SEPPIA_TEST_CHECK(sp.start_t > sp.win_start);
        SEPPIA_TEST_CHECK(sp.win_end - sp.win_start <= 4u);
    }

    const auto capped = plan_spans(10, 1, WindowPlan{4, 2, 0, 0, 4});
    std::size_t scored = 0;
    for (const auto& sp : capped) scored += sp.win_end - sp.start_t;
    SEPPIA_TEST_EQ(scored, std::size_t{4});

    const auto peval = plan_spans(10, 2, WindowPlan{4, 2, 3, 0, 0});
    SEPPIA_TEST_EQ(peval.size(), std::size_t{3});
    SEPPIA_TEST_EQ(peval[0].start_t, std::size_t{2});
    SEPPIA_TEST_EQ(peval[1].start_t, std::size_t{5});
    SEPPIA_TEST_EQ(peval[1].win_start, std::size_t{1});
    SEPPIA_TEST_EQ(peval[2].start_t, std::size_t{8});
    SEPPIA_TEST_EQ(peval[2].win_start, std::size_t{4});

    const auto ptail = plan_spans(100, 1, WindowPlan{8, 4, 0, 64, 0});
    SEPPIA_TEST_EQ(ptail.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(ptail[0].start_t > ptail[0].win_start);
    SEPPIA_TEST_EQ(ptail[0].win_end - ptail[0].start_t, std::size_t{7});
    SEPPIA_TEST_EQ(ptail[0].win_end - ptail[0].win_start, std::size_t{8});

    SEPPIA_TEST_CHECK(plan_spans(0, 1, WindowPlan{4, 2, 0, 0, 0}).empty());
    SEPPIA_TEST_CHECK(plan_spans(1, 1, WindowPlan{4, 2, 0, 0, 0}).empty());
    SEPPIA_TEST_THROWS(plan_spans(10, 1, WindowPlan{4, 4, 0, 0, 0}), std::invalid_argument);
    SEPPIA_TEST_THROWS(plan_spans(10, 1, WindowPlan{4, 6, 0, 0, 0}), std::invalid_argument);
    SEPPIA_TEST_THROWS(plan_spans(10, 1, WindowPlan{4, 2, 2, 2, 0}), std::invalid_argument);
}

}  // namespace

int main() {
    return seppia::test::run("cli_ppl", [] {
        test_kahan_and_nll();
        test_csv_and_digest();
        test_corpus_loading();
        test_plan_spans();
    });
}
