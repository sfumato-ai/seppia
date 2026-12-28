#include "cli/validate_core.h"
#include "weights/io/gguf.h"
#include "gguf_writer.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia::cli::validate_core;

std::vector<float> sample_logits() {
    return {-1.5f, 0.25f, 3.75f, 1.10f, -0.40f, 2.05f, 0.0f, -2.25f};
}

void test_compare_and_fingerprint_happy_path() {
    const std::vector<float> ref = sample_logits();
    const nlohmann::json fp = make_stage_fingerprint(ref, 4);
    SEPPIA_TEST_EQ(fp.at("top_ids").size(), std::size_t{4});
    SEPPIA_TEST_EQ(fp.at("top_ids")[0].get<int>(), 2);
    SEPPIA_TEST_EQ(fp.at("top_ids")[1].get<int>(), 5);

    const StageMetrics exact = compare_logits(fp, ref);
    SEPPIA_TEST_CHECK(!exact.non_finite);
    SEPPIA_TEST_CHECK(exact.top1);
    SEPPIA_TEST_NEAR(exact.kl, 0.0, 1e-12);
    SEPPIA_TEST_NEAR(exact.max_diff, 0.0, 1e-12);

    std::vector<float> perturbed = ref;
    perturbed[2] -= 0.1f;
    perturbed[5] += 0.1f;
    const StageMetrics shift = compare_logits(fp, perturbed);
    SEPPIA_TEST_CHECK(!shift.non_finite);
    SEPPIA_TEST_CHECK(shift.top1);
    SEPPIA_TEST_CHECK(shift.kl > 1e-4);

    Totals tot;
    tot.add(shift);
    SEPPIA_TEST_CHECK(tot.passes(0.1, 0.1, 1.0));
    SEPPIA_TEST_CHECK(!tot.passes(1e-5, 1e-5, 1.0));

    const StageMetrics full_exact = compare_full_logits(ref, ref);
    SEPPIA_TEST_CHECK(!full_exact.non_finite);
    SEPPIA_TEST_CHECK(full_exact.top1);
    SEPPIA_TEST_NEAR(full_exact.kl, 0.0, 1e-12);
    SEPPIA_TEST_NEAR(full_exact.rmse, 0.0, 1e-12);
    SEPPIA_TEST_NEAR(full_exact.cosine, 1.0, 1e-12);

    const std::vector<float> saturated_tie = {-1.0f, 20.0f, 5.0f, 20.0f, 19.5f};
    SEPPIA_TEST_EQ(argmax_token(saturated_tie), 1);
    SEPPIA_TEST_NEAR(argmax_logit_gap(saturated_tie, 1), 0.0, 1e-12);
    SEPPIA_TEST_NEAR(argmax_logit_gap(saturated_tie, 3), 0.0, 1e-12);
    SEPPIA_TEST_NEAR(argmax_logit_gap(saturated_tie, 4), 0.5, 1e-12);
    SEPPIA_TEST_THROWS(argmax_logit_gap(saturated_tie, -1), std::out_of_range);
    SEPPIA_TEST_THROWS(argmax_logit_gap(saturated_tie, 5), std::out_of_range);
}

void test_symmetric_non_finite_rejection() {
    const std::vector<float> ref = sample_logits();
    const nlohmann::json fp = make_stage_fingerprint(ref, 4);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    for (float bad : {qnan, pinf, ninf}) {
        std::vector<float> cand = ref;
        cand[0] = bad;
        const StageMetrics m = compare_logits(fp, cand);
        SEPPIA_TEST_CHECK(m.non_finite);
        SEPPIA_TEST_CHECK(!m.top1);
        SEPPIA_TEST_CHECK(!std::isfinite(m.kl));

        Totals tot;
        tot.add(compare_logits(fp, ref));
        tot.add(m);
        SEPPIA_TEST_EQ(tot.non_finite_stages, 1);
        SEPPIA_TEST_CHECK(!std::isfinite(tot.max_kl));
        SEPPIA_TEST_CHECK(!std::isfinite(tot.mean_kl()));
        SEPPIA_TEST_CHECK(!tot.passes(10.0, 10.0, 0.0));

        const nlohmann::ordered_json summary =
            build_summary_json(false, tot, true, "pytorch_fp32");
        SEPPIA_TEST_CHECK(!summary.at("pass").get<bool>());
        SEPPIA_TEST_EQ(summary.at("non_finite_stages").get<int>(), 1);
        SEPPIA_TEST_CHECK(summary.at("max_kl").is_null());

        const StageMetrics full_c = compare_full_logits(ref, cand);
        SEPPIA_TEST_CHECK(full_c.non_finite);
        SEPPIA_TEST_CHECK(!full_c.top1);
        const StageMetrics full_r = compare_full_logits(cand, ref);
        SEPPIA_TEST_CHECK(full_r.non_finite);
        SEPPIA_TEST_CHECK(!full_r.top1);

        SEPPIA_TEST_THROWS(make_stage_fingerprint(cand, 4), std::invalid_argument);
        SEPPIA_TEST_THROWS(argmax_token(cand), std::invalid_argument);
    }

    nlohmann::json bad_lse = fp;
    bad_lse["logsumexp"] = nullptr;
    const StageMetrics m_lse = compare_logits(bad_lse, ref);
    SEPPIA_TEST_CHECK(m_lse.non_finite);
    SEPPIA_TEST_CHECK(!m_lse.top1);

    nlohmann::json bad_top = fp;
    bad_top["top_logits"][1] = nullptr;
    const StageMetrics m_top = compare_logits(bad_top, ref);
    SEPPIA_TEST_CHECK(m_top.non_finite);
    SEPPIA_TEST_CHECK(!m_top.top1);

    nlohmann::json nan_lse = fp;
    nan_lse["logsumexp"] = std::numeric_limits<double>::quiet_NaN();
    SEPPIA_TEST_CHECK(compare_logits(nan_lse, ref).non_finite);

    nlohmann::json inf_top = fp;
    inf_top["top_logits"][0] = std::numeric_limits<double>::infinity();
    SEPPIA_TEST_CHECK(compare_logits(inf_top, ref).non_finite);
}

void test_bounds_checks() {
    const std::vector<float> ref = sample_logits();
    const nlohmann::json fp = make_stage_fingerprint(ref, 4);

    SEPPIA_TEST_THROWS(compare_logits(fp, std::span<const float>{}), std::invalid_argument);
    SEPPIA_TEST_THROWS(compare_full_logits(ref, std::span<const float>(ref.data(), 4)),
                       std::invalid_argument);

    nlohmann::json empty_ids = fp;
    empty_ids["top_ids"] = nlohmann::json::array();
    empty_ids["top_logits"] = nlohmann::json::array();
    SEPPIA_TEST_THROWS(compare_logits(empty_ids, ref), std::invalid_argument);

    nlohmann::json mismatch = fp;
    mismatch["top_logits"].push_back(0.0);
    SEPPIA_TEST_THROWS(compare_logits(mismatch, ref), std::invalid_argument);

    nlohmann::json neg_id = fp;
    neg_id["top_ids"][0] = -1;
    SEPPIA_TEST_THROWS(compare_logits(neg_id, ref), std::out_of_range);

    nlohmann::json oob_id = fp;
    oob_id["top_ids"][0] = static_cast<int>(ref.size());
    SEPPIA_TEST_THROWS(compare_logits(oob_id, ref), std::out_of_range);
}

void test_magic_sniff_and_golden_parse() {
    const seppia::test::TempDir tmp("cli_validate_core");

    const auto bin_path = tmp.path() / "ref.bin";
    {
        std::ofstream out(bin_path, std::ios::binary);
        out.write(k_logits_magic.data(), static_cast<std::streamsize>(k_logits_magic.size()));
    }
    SEPPIA_TEST_EQ(sniff_logits_format(bin_path), LogitsFileFormat::binary_seplog1);

    const auto json_path = tmp.path() / "golden.dat";
    {
        std::ofstream out(json_path, std::ios::binary);
        out << "  \n{\"schema_version\": 1}";
    }
    SEPPIA_TEST_EQ(sniff_logits_format(json_path), LogitsFileFormat::json_golden);

    const auto bom_path = tmp.path() / "golden_bom.dat";
    {
        std::ofstream out(bom_path, std::ios::binary);
        out.put(static_cast<char>(0xEF));
        out.put(static_cast<char>(0xBB));
        out.put(static_cast<char>(0xBF));
        out << "{\"schema_version\": 1}";
    }
    SEPPIA_TEST_EQ(sniff_logits_format(bom_path), LogitsFileFormat::json_golden);

    const auto ext_path = tmp.path() / "empty.json";
    {
        std::ofstream out(ext_path, std::ios::binary);
        out << "[]";
    }
    SEPPIA_TEST_EQ(sniff_logits_format(ext_path), LogitsFileFormat::json_golden);

    const auto bad_path = tmp.path() / "garbage.bin";
    {
        std::ofstream out(bad_path, std::ios::binary);
        out << "NOT_A_VALID_FORMAT";
    }
    SEPPIA_TEST_THROWS(sniff_logits_format(bad_path), std::runtime_error);

    const std::vector<float> ref = sample_logits();
    const nlohmann::json fp = make_stage_fingerprint(ref, 4);
    nlohmann::json dec_step = fp;
    dec_step["input_token"] = 2;
    dec_step["pos"] = 3;

    const nlohmann::json raw_doc = {
        {"schema_version", 1},
        {"family", "muse_glimmer"},
        {"checkpoint_id", "tiny_muse_glimmer_2l"},
        {"reference_oracle", "pytorch_fp32"},
        {"prompts_sha256", "deadbeef"},
        {"max_kl_budget", 0.002},
        {"min_top1_agreement", 1.0},
        {"cases",
         nlohmann::json::array({{
             {"name", "hello"},
             {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"prompt_ids", nlohmann::json::array({1, 2, 3})},
             {"prefill", fp},
             {"decode", nlohmann::json::array({dec_step})},
             {"verify_m8", nlohmann::json::array({fp})},
             {"greedy_tokens", nlohmann::json::array({2, 2})},
         }})},
    };
    const GoldenDocument doc = parse_golden_document(raw_doc);
    SEPPIA_TEST_EQ(doc.family, std::string("muse_glimmer"));
    SEPPIA_TEST_EQ(doc.reference_oracle, std::string("pytorch_fp32"));
    SEPPIA_TEST_EQ(doc.cases.size(), std::size_t{1});
    SEPPIA_TEST_EQ(doc.cases[0].decode.size(), std::size_t{1});
    SEPPIA_TEST_EQ(doc.cases[0].verify_m8.size(), std::size_t{1});

    const Thresholds def_thr = resolve_thresholds(doc, false, 0.25, false, 0.05, false, 0.90);
    SEPPIA_TEST_NEAR(def_thr.max_kl, 0.002, 1e-12);
    SEPPIA_TEST_NEAR(def_thr.max_mean_kl, 0.002, 1e-12);
    SEPPIA_TEST_NEAR(def_thr.min_top1, 1.0, 1e-12);

    const Thresholds ov_thr = resolve_thresholds(doc, true, 0.05, true, 0.01, true, 0.95);
    SEPPIA_TEST_NEAR(ov_thr.max_kl, 0.05, 1e-12);
    SEPPIA_TEST_NEAR(ov_thr.max_mean_kl, 0.01, 1e-12);
    SEPPIA_TEST_NEAR(ov_thr.min_top1, 0.95, 1e-12);

    nlohmann::json bad_ver = raw_doc;
    bad_ver["schema_version"] = 99;
    SEPPIA_TEST_THROWS(parse_golden_document(bad_ver), std::invalid_argument);
}

void test_prompt_ids_verification() {
    const seppia::test::TempDir tmp("cli_validate_prompt");
    const auto gguf_path = tmp.child("tok.gguf");

    std::vector<std::string> tokens(259);
    std::vector<int32_t> token_types(259, 1);
    int extra_cp = 0;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = direct ? static_cast<uint32_t>(b) : (256u + static_cast<uint32_t>(extra_cp++));
        std::string utf8;
        if (cp < 0x80u) {
            utf8.push_back(static_cast<char>(cp));
        } else {
            utf8.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            utf8.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        tokens[static_cast<std::size_t>(b)] = std::move(utf8);
    }
    tokens[256] = "<|im_start|>";
    tokens[257] = "<|im_end|>";
    tokens[258] = "<|endoftext|>";
    token_types[256] = 3;
    token_types[257] = 3;
    token_types[258] = 3;

    seppia::test::GgufWriter w;
    w.header(0, 6);
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_str_array("tokenizer.ggml.tokens", tokens);
    w.kv_header("tokenizer.ggml.token_type", seppia::weights::gguf::ValueType::array);
    w.pod<uint32_t>(static_cast<uint32_t>(seppia::weights::gguf::ValueType::int32));
    w.pod<uint64_t>(static_cast<uint64_t>(token_types.size()));
    w.raw(token_types.data(), token_types.size() * sizeof(int32_t));
    w.kv_u32("tokenizer.ggml.eos_token_id", 257);
    w.kv_str("tokenizer.chat_template",
             "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.pad_to(32);
    w.write_to(gguf_path);

    const seppia::weights::gguf::File gf(gguf_path);
    seppia::text::ChatDialect dialect{};
    dialect.name = "chatml";
    dialect.add_generation_prompt = true;
    const seppia::text::ChatFormat fmt = seppia::text::ChatFormat::from_gguf(gf, dialect);

    const nlohmann::ordered_json msgs =
        nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hello"}}});
    const auto rendered = fmt.render(msgs, nlohmann::ordered_json(), seppia::text::ChatOptions{});

    GoldenCase gc{};
    gc.name = "chat";
    gc.messages = msgs;
    gc.prompt_ids = rendered.ids;
    SEPPIA_TEST_CHECK(verify_case_prompt_ids(fmt, gc, ""));

    gc.prompt_ids.back() ^= 1;
    SEPPIA_TEST_CHECK(!verify_case_prompt_ids(fmt, gc, ""));
}

void test_concurrent_tsan_safety() {
    const std::vector<float> ref = sample_logits();
    const nlohmann::json fp = make_stage_fingerprint(ref, 4);
    constexpr int k_threads = 4;
    std::barrier sync(k_threads);
    std::vector<std::exception_ptr> errs(static_cast<std::size_t>(k_threads));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(k_threads));

    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                sync.arrive_and_wait();
                for (int i = 0; i < 64; ++i) {
                    const StageMetrics m = compare_logits(fp, ref);
                    SEPPIA_TEST_CHECK(!m.non_finite && m.top1);
                    const StageMetrics f = compare_full_logits(ref, ref);
                    SEPPIA_TEST_CHECK(!f.non_finite && f.top1);
                    const auto j = make_stage_fingerprint(ref, 4);
                    SEPPIA_TEST_EQ(j.at("top_ids")[0].get<int>(), 2);
                }
            } catch (...) {
                errs[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    for (const auto& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }
}

}  // namespace

int main() {
    return seppia::test::run("cli_validate_core", [] {
        test_compare_and_fingerprint_happy_path();
        test_symmetric_non_finite_rejection();
        test_bounds_checks();
        test_magic_sniff_and_golden_parse();
        test_prompt_ids_verification();
        test_concurrent_tsan_safety();
    });
}
