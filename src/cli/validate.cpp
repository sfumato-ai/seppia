#include "cli/args.h"
#include "cli/bench_suite.h"
#include "cli/commands.h"
#include "cli/validate_core.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/validate.h"
#include "seppia/engine.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

using validate_core::GoldenCase;
using validate_core::GoldenDocument;
using validate_core::LogitsFileFormat;
using validate_core::StageMetrics;
using validate_core::Thresholds;
using validate_core::Totals;
using validate_core::argmax_token;
using validate_core::build_summary_json;
using validate_core::compare_full_logits;
using validate_core::compare_logits;
using validate_core::has_json_extension;
using validate_core::k_logits_magic;
using validate_core::make_stage_fingerprint;
using validate_core::parse_golden_document;
using validate_core::resolve_thresholds;
using validate_core::sniff_logits_format;
using validate_core::verify_case_prompt_ids;

constexpr double k_gap_edges[5] = {0.1, 0.25, 0.5, 1.0, 2.0};

struct Gaps {
    std::size_t tokens = 0;
    std::size_t other = 0;
    std::size_t over[5]{};
    std::size_t over_margin = 0;
    double max = 0.0;
};

nlohmann::json load_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + os::path_utf8(path));
    return nlohmann::json::parse(in);
}

nlohmann::ordered_json prompt_messages(const nlohmann::json& item) {
    if (item.contains("messages")) {
        return nlohmann::ordered_json::parse(item.at("messages").dump());
    }
    return nlohmann::ordered_json::array(
        {{{"role", "user"}, {"content", item.at("prompt").get<std::string>()}}});
}

text::RenderedPrompt render_prompt_item(const text::ChatFormat& fmt, const nlohmann::json& item,
                                        const std::string& default_effort) {
    text::ChatOptions chat_opts;
    const std::string eff = item.value("effort", default_effort);
    if (!eff.empty()) chat_opts.reasoning_effort = eff;
    return fmt.render(prompt_messages(item), nlohmann::ordered_json(), chat_opts);
}

bool matches_filter(const std::string& name, const std::string& filter) {
    if (filter.empty()) return true;
    for (const std::string_view part : parse::split(filter, ',')) {
        if (!part.empty() && name.find(part) != std::string::npos) return true;
    }
    return false;
}

void run_pieces(const Options& opt, const std::vector<nlohmann::json>& cases, Totals& tot) {
    validate::LogitsSession session(opt);
    for (const auto& c : cases) {
        const std::string name = c.at("name").get<std::string>();
        const std::vector<int32_t> ids = c.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<float> pre_logits = session.prefill_logits(ids);
        const StageMetrics pre = compare_golden_logits(c.at("prefill"), pre_logits);
        tot.add(pre);
        std::printf("%-22s prefill (%5zu tokens): KL %.3e  top1 %s  max|dlogit| %.4f\n",
                    name.c_str(), ids.size(), pre.kl, pre.top1 ? "ok" : "MISS", pre.max_diff);

        double sum_kl = 0.0;
        double max_kl = 0.0;
        double max_diff = 0.0;
        int agree = 0;
        int steps = 0;
        for (const auto& step : c.at("decode")) {
            const std::vector<float> dec_logits = session.decode_logits(
                step.at("input_token").get<int32_t>(), step.at("pos").get<int>());
            const StageMetrics s = compare_golden_logits(step, dec_logits);
            tot.add(s);
            sum_kl += s.kl;
            max_kl = std::max(max_kl, s.kl);
            max_diff = std::max(max_diff, s.max_diff);
            agree += s.top1 ? 1 : 0;
            ++steps;
        }
        std::printf("%-22s decode  (%2d steps):     KL mean %.3e max %.3e  top1 %d/%d  max|dlogit| %.4f\n",
                    name.c_str(), steps, steps ? sum_kl / steps : 0.0, max_kl, agree, steps, max_diff);
    }
}

void run_generate(const Options& opt, const std::vector<nlohmann::json>& cases, Totals& tot) {
    auto engine = open_engine(opt);
    for (const auto& c : cases) {
        const std::string name = c.at("name").get<std::string>();
        const std::vector<int32_t> ids = c.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t> want = c.at("greedy_tokens").get<std::vector<int32_t>>();
        std::vector<int32_t> got;
        Sampling greedy;
        greedy.temperature = 0.0f;
        const GenerateStats st = engine->generate(
            Prompt{ids, {}}, static_cast<int>(want.size()), greedy, {},
            [&](std::span<const int32_t> chunk) {
                got.insert(got.end(), chunk.begin(), chunk.end());
                return true;
            });
        std::size_t match = 0;
        while (match < want.size() && match < got.size() && want[match] == got[match]) ++match;
        StageMetrics s;
        s.top1 = match == want.size();
        tot.add(s);
        std::printf("%-22s generate: %zu/%zu greedy tokens match  (prefill %.3f s, decode %.3f s, %d tokens)\n",
                    name.c_str(), match, want.size(), st.prefill_s, st.decode_s, st.generated_tokens);
    }
}

struct PathGapResult {
    std::size_t non_argmax = 0;
    std::size_t over_margin = 0;
    int first_diff = -1;
    double max_gap = 0.0;
};

PathGapResult check_token_gaps(validate::LogitsSession& session, std::span<const int32_t> prompt,
                               std::span<const int32_t> out, double tie_margin, Gaps& gaps) {
    std::vector<float> logits = session.prefill_logits(prompt);
    PathGapResult r{};
    for (std::size_t k = 0; k < out.size(); ++k) {
        if (k > 0) {
            logits = session.decode_logits(out[k - 1], static_cast<int>(prompt.size() + k - 1));
        }
        const int32_t best = argmax_token(logits);
        if (best == out[k]) continue;
        if (out[k] < 0 || static_cast<std::size_t>(out[k]) >= logits.size()) {
            throw std::out_of_range("emitted token id " + std::to_string(out[k]) +
                                    " out of logits range [0, " + std::to_string(logits.size()) +
                                    ")");
        }
        ++r.non_argmax;
        if (r.first_diff < 0) r.first_diff = static_cast<int>(k);
        const double gap = static_cast<double>(logits[static_cast<std::size_t>(best)]) -
                           static_cast<double>(logits[static_cast<std::size_t>(out[k])]);
        r.max_gap = std::max(r.max_gap, gap);
        for (int e = 0; e < 5; ++e) {
            if (gap > k_gap_edges[e]) ++gaps.over[e];
        }
        if (gap > tie_margin) {
            ++r.over_margin;
            ++gaps.over_margin;
        }
    }
    gaps.tokens += out.size();
    gaps.other += r.non_argmax;
    gaps.max = std::max(gaps.max, r.max_gap);
    return r;
}

void run_path(Options opt, const std::vector<nlohmann::json>& cases, int path_tokens, bool with_spec,
              double tie_margin, double max_gap_rate, Totals& tot, Gaps& gaps) {
    std::size_t longest = 0;
    for (const auto& c : cases) longest = std::max(longest, c.at("prompt_ids").size());
    opt.overrides.ctx = compute_path_ctx(opt, longest, path_tokens);

    std::vector<std::vector<int32_t>> emitted(cases.size());
    {
        auto engine = open_engine(opt);
        Sampling greedy;
        greedy.temperature = 0.0f;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const std::vector<int32_t> ids = cases[i].at("prompt_ids").get<std::vector<int32_t>>();
            const GenerateStats st = engine->generate(
                Prompt{ids, {}}, path_tokens, greedy, {},
                [&](std::span<const int32_t> chunk) {
                    emitted[i].insert(emitted[i].end(), chunk.begin(), chunk.end());
                    return true;
                });
            const std::string name = cases[i].at("name").get<std::string>();
            std::printf("%-22s generated %zu tokens at %.1f tok/s%s\n", name.c_str(), emitted[i].size(),
                        st.decode_s > 0.0 ? static_cast<double>(st.generated_tokens) / st.decode_s : 0.0,
                        with_spec ? (", " + std::to_string(st.spec_rounds) + " rounds").c_str() : "");
        }
    }

    opt = make_phase2_logits_options(opt);
    validate::LogitsSession session(opt);
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const std::string name = cases[i].at("name").get<std::string>();
        const std::vector<int32_t> ids = cases[i].at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t>& out = emitted[i];
        const PathGapResult r = check_token_gaps(session, ids, out, tie_margin, gaps);

        StageMetrics s;
        const bool margin_ok = max_gap_rate >= 0.0 || r.max_gap <= (with_spec ? tie_margin : 0.0);
        s.top1 = static_cast<int>(out.size()) == path_tokens && margin_ok &&
                 static_cast<int>(r.non_argmax) <= (with_spec ? path_tokens / 20 : 0);
        s.max_diff = r.max_gap;
        tot.add(s);
        std::printf("%-22s path: %zu tokens, %zu not plain argmax (first at %d), largest gap %.4f logits  %s\n",
                    name.c_str(), out.size(), r.non_argmax, r.first_diff, r.max_gap, s.top1 ? "ok" : "FAIL");
    }
}

int run_record_logits(const Options& opt, const std::filesystem::path& prompts_path,
                      const std::filesystem::path& out_path, int decode_steps,
                      const std::string& effort) {
    const nlohmann::json prompts = load_json(prompts_path);
    const text::ChatFormat fmt = models::load_chat_format(opt.model_path);
    validate::LogitsSession session(opt);

    if (has_json_extension(out_path)) {
        const models::DetectedModel det = models::detect_model(opt.model_path);
        const models::Family* fam = models::find_family(det.family);
        nlohmann::ordered_json cases_json = nlohmann::ordered_json::array();
        std::size_t total_stages = 0;
        for (const auto& item : prompts) {
            const std::string name = item.at("name").get<std::string>();
            const nlohmann::ordered_json msgs = prompt_messages(item);
            const text::RenderedPrompt rendered = render_prompt_item(fmt, item, effort);
            const std::vector<float> pre_logits = session.prefill_logits(rendered.ids);
            nlohmann::ordered_json pre_fp = make_stage_fingerprint(pre_logits);
            int32_t next_tok = argmax_token(pre_logits);
            ++total_stages;

            nlohmann::ordered_json dec_arr = nlohmann::ordered_json::array();
            std::vector<int32_t> greedy_tokens;
            greedy_tokens.reserve(static_cast<std::size_t>(std::max(0, decode_steps)) + 1u);
            greedy_tokens.push_back(next_tok);
            for (int s = 0; s < decode_steps; ++s) {
                const int pos = static_cast<int>(rendered.ids.size()) + s;
                const std::vector<float> dec_logits = session.decode_logits(next_tok, pos);
                nlohmann::ordered_json step_fp = make_stage_fingerprint(dec_logits);
                step_fp["input_token"] = next_tok;
                step_fp["pos"] = pos;
                dec_arr.push_back(std::move(step_fp));
                next_tok = argmax_token(dec_logits);
                greedy_tokens.push_back(next_tok);
                ++total_stages;
            }

            nlohmann::ordered_json entry;
            entry["name"] = name;
            entry["messages"] = msgs;
            if (const std::string eff = item.value("effort", effort); !eff.empty()) {
                entry["effort"] = eff;
            }
            entry["prompt_ids"] = rendered.ids;
            entry["prefill"] = std::move(pre_fp);
            entry["decode"] = std::move(dec_arr);
            entry["greedy_tokens"] = std::move(greedy_tokens);
            cases_json.push_back(std::move(entry));
            std::printf("%-22s recorded %zu prompt tok + %d decode steps (json)\n",
                        name.c_str(), rendered.ids.size(), std::max(0, decode_steps));
        }

        nlohmann::ordered_json doc;
        doc["schema_version"] = 1;
        doc["family"] = fam != nullptr ? std::string(fam->name) : std::string("unknown");
        doc["checkpoint_id"] = opt.model_path.filename().string();
        doc["reference_oracle"] = "seppia_bf16_eager";
        doc["max_kl_budget"] = 0.005;
        doc["min_top1_agreement"] = 1.0;
        doc["cases"] = std::move(cases_json);
        bench::write_json(out_path, doc);
        std::printf("recorded %zu stages to %s\n", total_stages, out_path.string().c_str());
        return 0;
    }

    nlohmann::ordered_json header_cases = nlohmann::ordered_json::array();
    std::vector<std::vector<float>> stage_logits;
    std::size_t vocab_size = 0;

    for (const auto& item : prompts) {
        const std::string name = item.at("name").get<std::string>();
        const text::RenderedPrompt rendered = render_prompt_item(fmt, item, effort);
        std::vector<float> logits = session.prefill_logits(rendered.ids);
        if (vocab_size == 0) vocab_size = logits.size();
        int32_t next_tok = argmax_token(logits);
        stage_logits.push_back(std::move(logits));

        std::vector<int32_t> decode_tokens;
        decode_tokens.reserve(static_cast<std::size_t>(std::max(0, decode_steps)));
        for (int s = 0; s < decode_steps; ++s) {
            decode_tokens.push_back(next_tok);
            const int pos = static_cast<int>(rendered.ids.size()) + s;
            std::vector<float> dec = session.decode_logits(next_tok, pos);
            next_tok = argmax_token(dec);
            stage_logits.push_back(std::move(dec));
        }

        nlohmann::ordered_json entry;
        entry["name"] = name;
        entry["prompt_ids"] = rendered.ids;
        entry["decode_tokens"] = decode_tokens;
        header_cases.push_back(std::move(entry));
        std::printf("%-22s recorded %zu prompt tok + %zu decode steps\n",
                    name.c_str(), rendered.ids.size(), decode_tokens.size());
    }

    nlohmann::ordered_json header;
    header["vocab_size"] = vocab_size;
    header["cases"] = std::move(header_cases);
    const std::string header_str = header.dump();
    const uint64_t header_bytes = static_cast<uint64_t>(header_str.size());

    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + out_path.string());
    out.write(k_logits_magic.data(), static_cast<std::streamsize>(k_logits_magic.size()));
    out.write(reinterpret_cast<const char*>(&header_bytes), sizeof(header_bytes));
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    for (const auto& vec : stage_logits) {
        out.write(reinterpret_cast<const char*>(vec.data()),
                  static_cast<std::streamsize>(vec.size() * sizeof(float)));
    }
    if (!out) throw std::runtime_error("write failed for " + out_path.string());
    std::printf("recorded %zu stages (%zu vocab) to %s\n",
                stage_logits.size(), vocab_size, out_path.string().c_str());
    return 0;
}

std::pair<bool, nlohmann::ordered_json> eval_shape_totals(const char* label, const Totals& t,
                                                          const Thresholds& thr) {
    const double top1 = t.top1_rate();
    const double mean_kl = t.mean_kl();
    const double mean_rmse = t.mean_rmse();
    const double mean_cosine = t.mean_cosine();
    const bool pass = t.passes(thr.max_kl, thr.max_mean_kl, thr.min_top1);
    std::printf(
        "  shape %-16s %s: %d stages, top1 %.4f (%d/%d), KL mean %.3e max %.3e, non_finite %d, "
        "RMSE %.4f, cos %.6f\n",
        label, pass ? "PASS" : "FAIL", t.stages, top1, t.top1, t.stages, mean_kl, t.max_kl,
        t.non_finite_stages, mean_rmse, mean_cosine);
    nlohmann::ordered_json j;
    j["pass"] = pass;
    j["stages"] = t.stages;
    j["top1_matches"] = t.top1;
    j["top1_rate"] = top1;
    j["mean_kl"] = mean_kl;
    j["max_kl"] = t.max_kl;
    j["non_finite_stages"] = t.non_finite_stages;
    j["mean_rmse"] = mean_rmse;
    j["max_rmse"] = t.max_rmse;
    j["mean_cosine"] = mean_cosine;
    j["min_cosine"] = t.min_cosine;
    j["max_abs_diff"] = t.max_diff;
    return {pass, std::move(j)};
}

int run_compare_logits_json(const Options& opt, const std::filesystem::path& ref_path,
                            bool has_max_kl_override, double max_kl_override,
                            bool has_max_mean_kl_override, double max_mean_kl_override,
                            bool has_min_top1_override, double min_top1_override,
                            const std::string& effort, const std::filesystem::path& json_out) {
    const GoldenDocument doc = parse_golden_document(load_json(ref_path));
    const Thresholds thr = resolve_thresholds(
        doc, has_max_kl_override, max_kl_override, has_max_mean_kl_override, max_mean_kl_override,
        has_min_top1_override, min_top1_override);

    bool any_messages = false;
    bool any_verify_m8 = false;
    for (const GoldenCase& gc : doc.cases) {
        if (gc.messages.has_value()) any_messages = true;
        if (!gc.verify_m8.empty()) any_verify_m8 = true;
    }

    std::optional<text::ChatFormat> chat_fmt;
    if (any_messages) {
        chat_fmt.emplace(models::load_chat_format(opt.model_path));
    }

    validate::LogitsSession session(opt, /*enable_multi_shape=*/any_verify_m8);
    const bool has_m8 = any_verify_m8 && session.supports_verify_width(8);

    Totals tot_m1;
    Totals tot_m8;
    bool prompt_ids_match = true;
    nlohmann::ordered_json case_reports = nlohmann::ordered_json::array();

    for (const GoldenCase& gc : doc.cases) {
        bool case_prompt_ok = true;
        if (chat_fmt.has_value() && gc.messages.has_value()) {
            std::vector<int32_t> rendered_ids;
            case_prompt_ok = verify_case_prompt_ids(*chat_fmt, gc, effort, &rendered_ids);
            if (!case_prompt_ok) {
                prompt_ids_match = false;
                std::fprintf(stderr,
                             "seppia validate: case '%s' prompt_ids mismatch (rendered %zu != golden %zu)\n",
                             gc.name.c_str(), rendered_ids.size(), gc.prompt_ids.size());
            }
        }

        Totals case_tot;
        const std::vector<float> pre_logits = session.prefill_logits(gc.prompt_ids);
        const StageMetrics pre = compare_logits(gc.prefill, pre_logits);
        tot_m1.add(pre);
        case_tot.add(pre);

        std::vector<int32_t> dec_toks;
        dec_toks.reserve(gc.decode.size());
        for (const auto& step : gc.decode) {
            dec_toks.push_back(step.input_token);
            const std::vector<float> dec_logits = session.decode_logits(step.input_token, step.pos);
            const StageMetrics m = compare_logits(step.fingerprint, dec_logits);
            tot_m1.add(m);
            case_tot.add(m);
        }

        if (has_m8 && !gc.verify_m8.empty() && !dec_toks.empty()) {
            const auto rows_m8 = session.verify_width_logits(gc.prompt_ids, dec_toks, 8);
            const std::size_t n_cmp = std::min(rows_m8.size(), gc.verify_m8.size());
            for (std::size_t r = 0; r < n_cmp; ++r) {
                tot_m8.add(compare_logits(gc.verify_m8[r], rows_m8[r]));
            }
        }

        std::printf("%-22s (%2d stages): KL mean %.3e max %.3e  top1 %d/%d  non_finite %d  prompt_ids %s\n",
                    gc.name.c_str(), case_tot.stages, case_tot.mean_kl(), case_tot.max_kl,
                    case_tot.top1, case_tot.stages, case_tot.non_finite_stages,
                    case_prompt_ok ? "ok" : "MISMATCH");

        nlohmann::ordered_json cr;
        cr["name"] = gc.name;
        cr["stages"] = case_tot.stages;
        cr["top1_matches"] = case_tot.top1;
        cr["top1_rate"] = case_tot.top1_rate();
        cr["mean_kl"] = case_tot.mean_kl();
        cr["max_kl"] = case_tot.max_kl;
        cr["non_finite_stages"] = case_tot.non_finite_stages;
        cr["prompt_ids_match"] = case_prompt_ok;
        cr["max_abs_diff"] = case_tot.max_diff;
        case_reports.push_back(std::move(cr));
    }

    const auto [m1_ok, m1_json] = eval_shape_totals("M=1", tot_m1, thr);
    nlohmann::ordered_json shapes;
    shapes["m1"] = m1_json;
    bool ok = m1_ok && prompt_ids_match;
    if (tot_m8.stages > 0) {
        const auto [m8_ok, m8_json] = eval_shape_totals("M=8 (graph)", tot_m8, thr);
        shapes["m8"] = m8_json;
        ok = ok && m8_ok;
    }

    std::printf(
        "%s: %d M=1 stages, top1 %.4f (%d/%d), KL mean %.3e max %.3e, non_finite %d, prompt_ids %s\n",
        ok ? "PASS" : "FAIL", tot_m1.stages, tot_m1.top1_rate(), tot_m1.top1, tot_m1.stages,
        tot_m1.mean_kl(), tot_m1.max_kl, tot_m1.non_finite_stages,
        prompt_ids_match ? "ok" : "MISMATCH");

    if (!json_out.empty()) {
        bench::write_json(
            json_out,
            build_summary_json(ok, tot_m1, prompt_ids_match, doc.reference_oracle,
                               std::move(shapes), std::move(case_reports)));
    }
    return ok ? 0 : 1;
}

int run_compare_logits(const Options& opt, const std::filesystem::path& ref_path,
                       bool has_max_kl_override, double max_kl_override,
                       bool has_max_mean_kl_override, double max_mean_kl_override,
                       bool has_min_top1_override, double min_top1_override,
                       const std::string& effort, const std::filesystem::path& json_out) {
    if (sniff_logits_format(ref_path) == LogitsFileFormat::json_golden) {
        return run_compare_logits_json(opt, ref_path, has_max_kl_override, max_kl_override,
                                       has_max_mean_kl_override, max_mean_kl_override,
                                       has_min_top1_override, min_top1_override, effort, json_out);
    }

    const Thresholds thr{
        .max_kl = has_max_kl_override ? max_kl_override : 0.15,
        .max_mean_kl = has_max_mean_kl_override ? max_mean_kl_override : 0.02,
        .min_top1 = has_min_top1_override ? min_top1_override : 0.99,
    };

    std::ifstream in(ref_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + os::path_utf8(ref_path));
    const LogitsBinaryHeader bin_hdr = read_logits_binary_header(in);
    const nlohmann::json& header = bin_hdr.doc;
    const std::size_t vocab_size = bin_hdr.vocab_size;
    validate::LogitsSession session(opt, /*enable_multi_shape=*/true);
    const bool has_m8 = session.supports_verify_width(8);
    const bool has_r20 = session.supports_batch_verify(4, 20);

    Totals tot_m1;
    Totals tot_m8;
    Totals tot_r20;
    int r20_round2_stages = 0;
    nlohmann::ordered_json case_reports = nlohmann::ordered_json::array();

    auto read_stage = [&](std::vector<float>& dst) {
        dst.resize(vocab_size);
        in.read(reinterpret_cast<char*>(dst.data()),
                static_cast<std::streamsize>(vocab_size * sizeof(float)));
        if (!in) throw std::runtime_error("truncated logits tensor data");
    };

    for (const auto& c : header.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const std::vector<int32_t> ids = c.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t> dec_toks = c.at("decode_tokens").get<std::vector<int32_t>>();

        std::vector<std::vector<float>> ref_stages(1u + dec_toks.size());
        for (auto& ref_vec : ref_stages) read_stage(ref_vec);

        Totals case_tot;
        const std::vector<float> pre_logits = session.prefill_logits(ids);
        const StageMetrics pre = compare_full_logits(ref_stages[0], pre_logits);
        tot_m1.add(pre);
        case_tot.add(pre);

        for (std::size_t s = 0; s < dec_toks.size(); ++s) {
            const std::vector<float> dec_logits =
                session.decode_logits(dec_toks[s], static_cast<int>(ids.size() + s));
            const StageMetrics m = compare_full_logits(ref_stages[1u + s], dec_logits);
            tot_m1.add(m);
            case_tot.add(m);
        }

        if (has_m8 && !dec_toks.empty()) {
            const auto rows_m8 = session.verify_width_logits(ids, dec_toks, 8);
            for (std::size_t r = 0; r < rows_m8.size(); ++r) {
                tot_m8.add(compare_full_logits(ref_stages[1u + r], rows_m8[r]));
            }
        }

        if (has_r20 && !dec_toks.empty()) {
            const auto rows_r20 = session.verify_batch_rounds_logits(ids, dec_toks, 4, 5, 2);
            for (const auto& row : rows_r20) {
                if (row.step_index >= 0 &&
                    static_cast<std::size_t>(1 + row.step_index) < ref_stages.size()) {
                    tot_r20.add(compare_full_logits(
                        ref_stages[static_cast<std::size_t>(1 + row.step_index)], row.logits));
                    if (row.round >= 1) ++r20_round2_stages;
                }
            }
        }

        std::printf("%-22s (%2d stages): KL mean %.3e max %.3e  top1 %d/%d  RMSE %.4f  cos %.6f\n",
                    name.c_str(), case_tot.stages, case_tot.mean_kl(), case_tot.max_kl,
                    case_tot.top1, case_tot.stages, case_tot.mean_rmse(), case_tot.mean_cosine());

        nlohmann::ordered_json cr;
        cr["name"] = name;
        cr["stages"] = case_tot.stages;
        cr["top1_matches"] = case_tot.top1;
        cr["top1_rate"] = case_tot.top1_rate();
        cr["mean_kl"] = case_tot.mean_kl();
        cr["max_kl"] = case_tot.max_kl;
        cr["non_finite_stages"] = case_tot.non_finite_stages;
        cr["mean_rmse"] = case_tot.mean_rmse();
        cr["mean_cosine"] = case_tot.mean_cosine();
        cr["max_abs_diff"] = case_tot.max_diff;
        case_reports.push_back(std::move(cr));
    }

    const auto [m1_ok, m1_json] = eval_shape_totals("M=1", tot_m1, thr);
    nlohmann::ordered_json shapes;
    shapes["m1"] = m1_json;
    bool ok = m1_ok;
    if (tot_m8.stages > 0) {
        const auto [m8_ok, m8_json] = eval_shape_totals("M=8 (graph)", tot_m8, thr);
        shapes["m8"] = m8_json;
        ok = ok && m8_ok;
    }
    if (tot_r20.stages > 0) {
        const auto [r20_ok, r20_json] = eval_shape_totals("R=20 (4x5 x2)", tot_r20, thr);
        nlohmann::ordered_json r20_doc = r20_json;
        r20_doc["round2_stages"] = r20_round2_stages;
        shapes["r20"] = std::move(r20_doc);
        ok = ok && r20_ok;
    }

    std::printf(
        "%s: %d M=1 stages, top1 %.4f (%d/%d), KL mean %.3e max %.3e, non_finite %d, RMSE %.4f, "
        "cos %.6f\n",
        ok ? "PASS" : "FAIL", tot_m1.stages, tot_m1.top1_rate(), tot_m1.top1, tot_m1.stages,
        tot_m1.mean_kl(), tot_m1.max_kl, tot_m1.non_finite_stages, tot_m1.mean_rmse(),
        tot_m1.mean_cosine());

    if (!json_out.empty()) {
        bench::write_json(
            json_out,
            build_summary_json(ok, tot_m1, true, "seplog1_binary", std::move(shapes),
                               std::move(case_reports)));
    }
    return ok ? 0 : 1;
}

int run_gen_prompts(const Options& opt, const std::filesystem::path& prompts_path, int gen_tokens,
                    const std::string& effort, double temperature,
                    const std::filesystem::path& json_out) {
    const nlohmann::json prompts = load_json(prompts_path);
    const text::ChatFormat fmt = models::load_chat_format(opt.model_path);
    const std::vector<int32_t> stop = fmt.stop_ids();
    auto engine = open_engine(opt);
    const LiveStats live = engine->live_stats();

    nlohmann::ordered_json items = nlohmann::ordered_json::array();
    for (const auto& item : prompts) {
        const std::string name = item.at("name").get<std::string>();
        const text::RenderedPrompt rendered = render_prompt_item(fmt, item, effort);
        const int cap = item.value("max_tokens", gen_tokens);

        Sampling sampling;
        sampling.temperature = static_cast<float>(temperature);
        sampling.seed = 0;

        std::vector<int32_t> out_ids;
        const GenerateStats st = engine->generate(
            Prompt{rendered.ids, {}}, cap, sampling, stop,
            [&](std::span<const int32_t> chunk) {
                out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
                return true;
            });

        const text::Completion comp = fmt.parse(out_ids, rendered.prefill_ids);
        std::printf("%-22s prompt=%5d gen=%4d tok  decode=%.3fs  rounds=%d\n",
                    name.c_str(), st.prompt_tokens, st.generated_tokens, st.decode_s, st.spec_rounds);

        nlohmann::ordered_json row;
        row["name"] = name;
        row["prompt_ids"] = rendered.ids;
        row["prompt_tokens"] = st.prompt_tokens;
        row["generated_tokens"] = st.generated_tokens;
        row["token_ids"] = out_ids;
        row["content"] = comp.content;
        row["reasoning"] = comp.reasoning_content;
        row["raw_text"] = fmt.tokenizer().decode_lossy(out_ids);
        row["prefill_s"] = st.prefill_s;
        row["decode_s"] = st.decode_s;
        row["ttft_s"] = st.ttft_s;
        row["spec_rounds"] = st.spec_rounds;
        row["spec_accepted_tokens"] = st.spec_accepted_tokens;
        items.push_back(std::move(row));
    }

    nlohmann::ordered_json doc;
    doc["model_id"] = std::string(engine->model_id());
    doc["gpu_name"] = live.gpu_name;
    doc["max_ctx_tokens"] = engine->max_ctx_tokens();
    doc["items"] = std::move(items);
    if (!json_out.empty()) bench::write_json(json_out, doc);
    return 0;
}

int run_verify_path(Options opt, const std::filesystem::path& gen_path, double tie_margin,
                    const std::filesystem::path& json_out) {
    const nlohmann::json gen_doc = load_json(gen_path);
    opt = make_phase2_logits_options(opt);
    validate::LogitsSession session(opt);

    Gaps gaps;
    nlohmann::ordered_json case_reports = nlohmann::ordered_json::array();
    for (const auto& item : gen_doc.at("items")) {
        const std::string name = item.at("name").get<std::string>();
        const std::vector<int32_t> ids = item.at("prompt_ids").get<std::vector<int32_t>>();
        const std::vector<int32_t> out = item.at("token_ids").get<std::vector<int32_t>>();

        const PathGapResult r = check_token_gaps(session, ids, out, tie_margin, gaps);
        std::printf("%-22s verify: %zu tok, %zu non-argmax (%zu > %.2f), max_gap %.4f\n",
                    name.c_str(), out.size(), r.non_argmax, r.over_margin, tie_margin, r.max_gap);
        nlohmann::ordered_json cr;
        cr["name"] = name;
        cr["tokens"] = out.size();
        cr["non_argmax"] = r.non_argmax;
        cr["over_margin"] = r.over_margin;
        cr["first_diff"] = r.first_diff;
        cr["max_gap"] = r.max_gap;
        case_reports.push_back(std::move(cr));
    }

    const bool ok = gaps.over_margin == 0 && gaps.max <= tie_margin;
    std::printf("%s: %zu tokens, %zu non-argmax, %zu above %.2f margin, max_gap %.4f\n",
                ok ? "PASS" : "FAIL", gaps.tokens, gaps.other, gaps.over_margin, tie_margin, gaps.max);

    if (!json_out.empty()) {
        nlohmann::ordered_json doc;
        doc["pass"] = ok;
        doc["tokens"] = gaps.tokens;
        doc["non_argmax"] = gaps.other;
        doc["over_margin"] = gaps.over_margin;
        doc["tie_margin"] = tie_margin;
        doc["max_gap"] = gaps.max;
        doc["non_argmax_rate"] = gaps.tokens > 0
                                     ? static_cast<double>(gaps.other) / static_cast<double>(gaps.tokens)
                                     : 0.0;
        doc["cases"] = std::move(case_reports);
        bench::write_json(json_out, doc);
    }
    return ok ? 0 : 1;
}

}

int validate(int argc, char** argv) {
    ValidateFlags f;
    ArgParser ap("seppia validate", "Verify logits, greedy generation, and speculative invariance.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    try {
        check_flags(ap, f);
    } catch (const std::invalid_argument& e) {
        std::cerr << "seppia validate: error: " << e.what() << "\n";
        return 2;
    }

    try {
        Options base = build_engine_options(ap, f.engine);
        require_folded_loras(base);
        if (base.model_path.empty()) {
            std::cerr << ap.usage() << "seppia validate: error: MODEL path is required\n";
            return 2;
        }
        if (f.engine.gpu_plan) {
            return run_gpu_plan_dry_run(
                base, !f.json_out.empty(),
                f.json_out.empty() ? std::filesystem::path{} : os::path_from_utf8(f.json_out));
        }

        if (!f.record_logits_path.empty()) {
            if (f.prompts_path.empty()) {
                std::cerr << "seppia validate: --record-logits requires --prompts FILE\n";
                return 2;
            }
            return run_record_logits(base, os::path_from_utf8(f.prompts_path),
                                     os::path_from_utf8(f.record_logits_path), f.decode_steps,
                                     f.effort);
        }
        if (!f.compare_logits_path.empty()) {
            return run_compare_logits(base, os::path_from_utf8(f.compare_logits_path),
                                      ap.given("--max-kl"), f.max_kl, ap.given("--max-mean-kl"),
                                      f.max_mean_kl, ap.given("--min-top1"), f.min_top1, f.effort,
                                      f.json_out.empty() ? std::filesystem::path{}
                                                         : os::path_from_utf8(f.json_out));
        }
        if (!f.verify_path_file.empty()) {
            return run_verify_path(base, os::path_from_utf8(f.verify_path_file), f.tie_margin,
                                   f.json_out.empty() ? std::filesystem::path{}
                                                      : os::path_from_utf8(f.json_out));
        }
        if (f.gen_tokens > 0) {
            if (f.prompts_path.empty()) {
                std::cerr << "seppia validate: --gen-tokens requires --prompts FILE\n";
                return 2;
            }
            return run_gen_prompts(base, os::path_from_utf8(f.prompts_path), f.gen_tokens, f.effort,
                                   f.temperature,
                                   f.json_out.empty() ? std::filesystem::path{}
                                                      : os::path_from_utf8(f.json_out));
        }

        const std::filesystem::path golden_dir = os::path_from_utf8(f.golden);
        if (!base.edit.ablation_path.has_value()) {
            const std::filesystem::path fallback_ablation = golden_dir / "ablation.safetensors";
            if (std::filesystem::exists(fallback_ablation)) base.edit.ablation_path = fallback_ablation;
        }

        const nlohmann::json manifest = load_json(golden_dir / "manifest.json");
        std::map<std::pair<bool, kv::Format>, std::vector<nlohmann::json>> groups;
        for (const auto& c : manifest.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            if (!matches_filter(name, f.cases_filter)) continue;
            kv::Format case_kv = kv::Format::bf16;
            if (c.contains("kv_format")) {
                const std::string fmt_name = c.at("kv_format").get<std::string>();
                const auto parsed = kv::parse(fmt_name);
                if (!parsed.has_value()) throw std::runtime_error("unknown manifest kv_format: " + fmt_name);
                case_kv = *parsed;
            } else if (c.value("kv_fp8", false)) {
                case_kv = kv::Format::fp8;
            }
            groups[{c.at("ablated").get<bool>(), case_kv}].push_back(
                load_json(golden_dir / c.at("file").get<std::string>()));
        }
        if (groups.empty()) {
            std::printf("no golden cases selected\n");
            return 1;
        }

        Totals tot;
        Gaps gaps;
        const bool with_spec =
            f.engine.spec ||
            (base.overrides.drafter.has_value() && *base.overrides.drafter != draft::Kind::none) ||
            (ap.given("--drafter") && f.engine.drafter == "auto") ||
            base.drafter.weights_path.has_value();
        for (const auto& [key, cases] : groups) {
            Options opt = base;
            if (!ap.given("--profile") && base.preset == gpu::Preset::auto_pick) {
                opt.preset = gpu::Preset::none;
            }
            if (!key.first) opt.edit.ablation_path.reset();
            if (!base.overrides.kv.has_value()) {
                opt.overrides.kv = key.second;
            }
            if (!base.overrides.dense.has_value()) {
                if (manifest.contains("dense_format")) {
                    const std::string fmt_name = manifest.at("dense_format").get<std::string>();
                    const auto parsed = weights::parse_dense(fmt_name);
                    if (!parsed.has_value()) throw std::runtime_error("unknown manifest dense_format: " + fmt_name);
                    opt.overrides.dense = *parsed;
                } else {
                    opt.overrides.dense = manifest.value("dense_fp8", true)
                                              ? weights::DenseFormat::fp8
                                              : weights::DenseFormat::bf16;
                }
            }
            if (!ap.given("--ctx")) {
                opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, manifest.value("max_ctx", 8192)};
            }
            if (!ap.given("--prefill-chunk")) {
                opt.overrides.prefill_chunk_tokens = manifest.value("prefill_chunk", 2048);
            }
            opt.overrides.vision_mode = gpu::VisionMode::off;
            if (!(f.generate_mode || f.path_tokens > 0) || !with_spec) {
                opt.overrides.drafter = draft::Kind::none;
            }

            const std::string_view active_kv = kv::name_of(*opt.overrides.kv);
            std::printf("== %s model, %.*s full-attention KV\n",
                        key.first ? "abliterated" : "original",
                        static_cast<int>(active_kv.size()), active_kv.data());
            if (f.path_tokens > 0) {
                run_path(opt, cases, f.path_tokens, with_spec, f.tie_margin, f.max_gap_rate, tot, gaps);
            } else if (f.generate_mode) {
                run_generate(opt, cases, tot);
            } else {
                run_pieces(opt, cases, tot);
            }
        }

        const double top1 = tot.top1_rate();
        const double mean_kl = tot.mean_kl();
        const bool skip_kl = f.generate_mode || f.path_tokens > 0;
        bool ok = tot.passes(f.max_kl, f.max_mean_kl, f.path_tokens > 0 ? 1.0 : f.min_top1, !skip_kl);
        if (f.path_tokens > 0) {
            const double rate = gaps.tokens > 0
                                    ? 1e4 * static_cast<double>(gaps.over_margin) / static_cast<double>(gaps.tokens)
                                    : 0.0;
            std::printf("gaps: %zu tokens, %zu not plain argmax; above 0.1/0.25/0.5/1/2: %zu/%zu/%zu/%zu/%zu; max %.4f; rate %.2f/10k",
                        gaps.tokens, gaps.other, gaps.over[0], gaps.over[1], gaps.over[2], gaps.over[3], gaps.over[4],
                        gaps.max, rate);
            if (f.max_gap_rate >= 0.0) {
                ok = ok && rate <= f.max_gap_rate;
                std::printf(" (limit %.2f)", f.max_gap_rate);
            }
            std::printf("\n");
        }
        std::printf("%s: %d stages, top1 %.3f, KL mean %.3e max %.3e, non_finite %d\n",
                    ok ? "PASS" : "FAIL", tot.stages, top1, mean_kl, tot.max_kl,
                    tot.non_finite_stages);
        if (!f.json_out.empty()) {
            const std::string oracle = manifest.value("reference_oracle", std::string("golden_dir"));
            bench::write_json(f.json_out, build_summary_json(ok, tot, true, oracle));
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia validate: %s\n", e.what());
        return 1;
    }
}

}
