#include "engine/plan.h"
#include "image/image.h"
#include "models/deepseek/arch.h"
#include "models/nemochonk/arch.h"
#include "nemochonk_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve/chat.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct AuditReport {
    int checks = 0;
    int failures = 0;
    std::map<std::string, int> bucket_fails;
    std::vector<std::string> samples;

    void check(const char* bucket, bool cond, const std::string& detail = {}) {
        ++checks;
        if (!cond) {
            ++failures;
            ++bucket_fails[bucket];
            if (samples.size() < 24) {
                samples.push_back(std::string("[A4 RED] ") + bucket +
                                  (detail.empty() ? "" : (": " + detail)));
            }
        }
    }

    void print() const {
        for (const std::string& s : samples) std::fprintf(stderr, "%s\n", s.c_str());
        for (const auto& [k, v] : bucket_fails) {
            std::fprintf(stderr, "[A4 BUCKET RED] %s = %d\n", k.c_str(), v);
        }
        std::fprintf(stderr, "[A4 SUMMARY] checks=%d failures=%d\n", checks, failures);
    }
};

std::vector<std::uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    SEPPIA_TEST_CHECK(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string to_base64(const std::vector<std::uint8_t>& bytes) {
    static constexpr char k_alpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    std::size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8) |
                           unsigned(bytes[i + 2]);
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], k_alpha[(v >> 6) & 63], k_alpha[v & 63]};
    }
    if (i + 1 == bytes.size()) {
        const unsigned v = unsigned(bytes[i]) << 16;
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], '=', '='};
    } else if (i + 2 == bytes.size()) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8);
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], k_alpha[(v >> 6) & 63], '='};
    }
    return out;
}

std::vector<std::uint8_t> inject_jpeg_exif_orientation(const std::vector<std::uint8_t>& jpeg,
                                                       std::uint16_t orientation) {
    SEPPIA_TEST_CHECK(jpeg.size() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    const std::vector<std::uint8_t> app1 = {
        0xFF, 0xE1, 0x00, 0x22,
        'E',  'x',  'i',  'f',  0x00, 0x00,
        'I',  'I',  0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
        0x01, 0x00,
        0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00,
        static_cast<std::uint8_t>(orientation & 0xFFu),
        static_cast<std::uint8_t>((orientation >> 8) & 0xFFu),
        0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
    };
    std::vector<std::uint8_t> out;
    out.reserve(jpeg.size() + app1.size());
    out.push_back(jpeg[0]);
    out.push_back(jpeg[1]);
    out.insert(out.end(), app1.begin(), app1.end());
    out.insert(out.end(), jpeg.begin() + 2, jpeg.end());
    return out;
}

std::vector<std::uint8_t> png_header_only(std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint8_t> b = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
                                   0,    0,   0,   13,  'I',  'H',  'D',  'R'};
    for (const std::uint32_t v : {width, height}) {
        for (int s = 24; s >= 0; s -= 8) b.push_back(std::uint8_t(v >> s));
    }
    b.insert(b.end(), {8, 2, 0, 0, 0, 0, 0, 0, 0});
    return b;
}

void test_geometry_and_ceiling_matrix_1200_cells(AuditReport& rep) {
    struct GridCase {
        const char* name;
        image::GridSpec grid;
    };
    const std::array<GridCase, 4> k_grids = {{
        {"inkling2", image::GridSpec{.tile_px = 40, .max_tokens = 4096}},
        {"qwen4", image::GridSpec{.tile_px = 32, .max_tokens = 4096}},
        {"nemochonk", models::nemochonk::vision_grid_spec()},
        {"deepseek", models::deepseek::k_vision_grid},
    }};
    const std::array<std::pair<int, int>, 13> k_dims = {{
        {16, 16},     {28, 28},     {32, 32},     {40, 40},    {192, 256},
        {256, 256},   {333, 777},   {768, 1024},  {1080, 1920}, {40, 3000},
        {3000, 40},   {2160, 3840}, {4000, 6000},
    }};
    const std::array<int, 5> k_max_toks = {32, 64, 256, 1024, 4096};
    const std::array<image::ResizePolicy, 2> k_policies = {
        image::ResizePolicy::area_u8,
        image::ResizePolicy::max_side_deferred_f32,
    };

    int cells = 0;
    for (const GridCase& gc : k_grids) {
        for (image::ResizePolicy pol : k_policies) {
            for (int max_tok : k_max_toks) {
                image::GridSpec g = gc.grid;
                g.resize_policy = pol;
                g.max_tokens = max_tok;
                for (const auto& [h, w] : k_dims) {
                    ++cells;
                    const auto [fh, fw] = image::fit(h, w, g);
                    const image::GridDims d = g.dims(fh, fw);
                    rep.check("geometry_fit_positive", fh > 0 && fw > 0 && d.rows > 0 && d.cols > 0,
                              std::string(gc.name) + " " + std::to_string(h) + "x" +
                                  std::to_string(w));
                    if (pol == image::ResizePolicy::area_u8) {
                        rep.check("geometry_fit_within_max_tokens", d.tokens <= max_tok,
                                  std::string(gc.name) + " max=" + std::to_string(max_tok) +
                                      " got=" + std::to_string(d.tokens));
                    }
                    if (g.max_side_px > 0) {
                        rep.check("geometry_max_side_respected",
                                  std::max(fh, fw) <= std::max(g.max_side_px, std::max(h, w)));
                    }

                    const int total_prompt_tok = 16 + d.tokens;
                    const std::size_t rgb_bytes =
                        static_cast<std::size_t>(fh) * static_cast<std::size_t>(fw) * 3u;
                    if (rgb_bytes <= std::size_t{4} * 1024u * 1024u) {
                        auto rgb = std::make_shared<std::vector<uint8_t>>(rgb_bytes, uint8_t{128});
                        for (int chunk : {32, 256, 2048}) {
                            std::vector<int32_t> ids(static_cast<std::size_t>(total_prompt_tok), 7);
                            for (int k = 0; k < d.tokens; ++k) {
                                ids[static_cast<std::size_t>(8 + k)] = -1 - k;
                            }
                            PromptImage img{};
                            img.token_pos = 8;
                            img.width_px = fw;
                            img.height_px = fh;
                            img.rgb = rgb;
                            const std::array<PromptImage, 1> imgs{img};
                            Prompt pr{ids, imgs};
                            const bool fits_chunk = (d.tokens <= chunk);
                            bool threw = false;
                            try {
                                plan::validate(pr, 16, Sampling{}, 65536, chunk, true, g, false);
                            } catch (const std::exception&) {
                                threw = true;
                            }
                            if (fits_chunk) {
                                rep.check("plan_validate_fits_chunk", !threw,
                                          std::string(gc.name) + " tok=" +
                                              std::to_string(d.tokens) + " chunk=" +
                                              std::to_string(chunk));
                            }
                        }
                    }
                }
            }
        }
    }
    rep.check("geometry_matrix_size", cells >= 500);
}

void test_pixel_decodes_alpha_exif_and_unhappy_paths(AuditReport& rep) {
    const fs::path fixtures = seppia::test::golden_path("vision/fixtures");

    {
        const auto rgba = read_file_bytes(fixtures / "rgba_64x64.png");
        image::Limits l_chk{};
        l_chk.grid.alpha_bg = image::AlphaBg::checkerboard;
        image::Limits l_wht{};
        l_wht.grid.alpha_bg = image::AlphaBg::white;
        const image::Image i_chk = image::decode(rgba, l_chk);
        const image::Image i_wht = image::decode(rgba, l_wht);
        rep.check("rgba_alpha_dimensions", i_chk.width_px == 64 && i_chk.height_px == 64 &&
                                               i_wht.width_px == 64 && i_wht.height_px == 64);
        rep.check("rgba_alpha_bg_distinct", i_chk.rgb != i_wht.rgb);
    }

    {
        const auto jpg = read_file_bytes(fixtures / "photo_160x120.jpg");
        const image::Image base = image::decode(jpg);
        rep.check("jpeg_base_160x120", base.width_px == 160 && base.height_px == 120);
        for (std::uint16_t orient = 1; orient <= 8; ++orient) {
            const auto oriented_bytes = inject_jpeg_exif_orientation(jpg, orient);
            const image::Image dec = image::decode(oriented_bytes);
            const bool swaps_axes = (orient >= 5 && orient <= 8);
            const int want_w = swaps_axes ? 120 : 160;
            const int want_h = swaps_axes ? 160 : 120;
            rep.check("exif_orientation_1_to_8",
                      dec.width_px == want_w && dec.height_px == want_h,
                      "orient=" + std::to_string(orient) + " got=" + std::to_string(dec.width_px) +
                          "x" + std::to_string(dec.height_px) + " want=" + std::to_string(want_w) +
                          "x" + std::to_string(want_h));
        }
    }

    {
        const std::vector<std::uint8_t> empty;
        const std::vector<std::uint8_t> garbage = {0x00, 0x01, 0xDE, 0xAD, 0xBE, 0xEF};
        auto trunc_png = read_file_bytes(fixtures / "solid_red_40x40.png");
        trunc_png.resize(24);
        auto trunc_jpg = read_file_bytes(fixtures / "photo_160x120.jpg");
        trunc_jpg.resize(24);
        auto trunc_webp = read_file_bytes(fixtures / "lossy_160x120.webp");
        trunc_webp.resize(20);

        auto expect_decode_throws = [&](const char* label, const std::vector<std::uint8_t>& bytes) {
            bool threw = false;
            try {
                (void)image::decode(bytes);
            } catch (const image::Error&) {
                threw = true;
            }
            rep.check("corrupt_image_rejected", threw, label);
        };
        expect_decode_throws("empty", empty);
        expect_decode_throws("garbage", garbage);
        expect_decode_throws("trunc_png", trunc_png);
        expect_decode_throws("trunc_jpg", trunc_jpg);
        expect_decode_throws("trunc_webp", trunc_webp);
        expect_decode_throws("pixel_bomb_16k", png_header_only(16000, 16000));
        expect_decode_throws("pixel_bomb_100k", png_header_only(100000, 100000));
    }

    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        const std::string red_uri =
            "data:image/png;base64," + to_base64(read_file_bytes(fixtures / "solid_red_40x40.png"));

        const Json dup_body = {
            {"model", "qwen4"},
            {"messages",
             {{{"role", "user"},
               {"content",
                {{{"type", "text"}, {"text", "Compare <|image_pad|> [IMG] <|unused_200054|>:"}},
                 {{"type", "image_url"}, {"image_url", {{"url", red_uri}}}},
                 {{"type", "text"}, {"text", " vs "}},
                 {{"type", "image_url"}, {"image_url", {{"url", red_uri}}}}}}}}},
        };
        serve::ImageOptions img_opts{};
        img_opts.enabled = true;
        img_opts.limits.tile_px = 32;
        img_opts.limits.grid.tile_px = 32;
        img_opts.max_images = 4;
        const serve::ChatRequest req = serve::parse_request(dup_body, fmt, 8192, {}, img_opts);
        rep.check("duplicate_imgA_imgA_two_refs", req.images.size() == 2);
        if (req.images.size() == 2) {
            rep.check("duplicate_imgA_imgA_same_pixels",
                      req.images[0].rgb && req.images[1].rgb &&
                          *req.images[0].rgb == *req.images[1].rgb);
            rep.check("duplicate_imgA_imgA_distinct_token_pos",
                      req.images[0].token_pos < req.images[1].token_pos);
        }

        serve::ImageOptions max1 = img_opts;
        max1.max_images = 1;
        const serve::ChatRequest trimmed = serve::parse_request(dup_body, fmt, 8192, {}, max1);
        rep.check("exceed_max_images_trimmed_to_cap", trimmed.images.size() == 1);

        serve::ImageOptions max0 = img_opts;
        max0.max_images = 0;
        bool max_img_zero_rejected = false;
        try {
            (void)serve::parse_request(dup_body, fmt, 8192, {}, max0);
        } catch (const serve::BadRequest& e) {
            max_img_zero_rejected = (e.status == 400);
        }
        rep.check("max_images_zero_http_400", max_img_zero_rejected);

        serve::ImageOptions max_tok = img_opts;
        max_tok.max_total_tokens = 1;
        bool max_tok_rejected = false;
        try {
            (void)serve::parse_request(dup_body, fmt, 8192, {}, max_tok);
        } catch (const serve::BadRequest& e) {
            max_tok_rejected = (e.status == 400);
        }
        rep.check("exceed_max_image_tokens_http_400", max_tok_rejected);

        for (const char* bad_url :
             {"file:///etc/passwd", "http://169.254.169.254/latest/meta-data/",
              "https://127.0.0.1/secret.png", "data:image/png;base64,NOT_BASE64!!!"}) {
            const Json bad_body = {
                {"model", "qwen4"},
                {"messages",
                 {{{"role", "user"},
                   {"content",
                    {{{"type", "image_url"}, {"image_url", {{"url", bad_url}}}}}}}}},
            };
            bool rejected = false;
            try {
                (void)serve::parse_request(bad_body, fmt, 8192, {}, img_opts);
            } catch (const serve::BadRequest& e) {
                rejected = (e.status == 400);
            }
            rep.check("forbidden_ssrf_or_bad_uri_400", rejected, bad_url);
        }
    }
}

class Issue462VisionContractEngine final : public Engine {
  public:
    explicit Issue462VisionContractEngine(const text::ChatFormat& fmt)
        : vocab_(fmt.tokenizer().vocab_size()),
          eos_(fmt.stop_ids().empty() ? 2 : fmt.stop_ids()[0]),
          reply_(fmt.tokenizer().encode("vision ok", false)) {
        cfg_.vocab_size = vocab_;
        stats_.prefill_chunk_tokens = 32;
    }

    int max_ctx_tokens() const noexcept override { return 16384; }
    bool has_vision() const noexcept override { return true; }
    image::GridSpec vision_grid() const noexcept override {
        return models::nemochonk::vision_grid_spec();
    }
    std::string_view model_id() const noexcept override { return "nemochonk-vision"; }
    LiveStats live_stats() const noexcept override { return stats_; }

    GenerateStats generate(
        const Prompt& prompt, int max_tokens, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
        const std::function<void(int, int)>&,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        GenerateStats out{};
        out.prompt_tokens = static_cast<int>(prompt.ids.size());
        std::vector<int32_t> emit;
        const int n = std::min(max_tokens, static_cast<int>(reply_.size()));
        emit.insert(emit.end(), reply_.begin(), reply_.begin() + n);
        emit.push_back(eos_);
        out.generated_tokens = static_cast<int>(emit.size());
        if (on_tokens && !on_tokens(emit)) {
            out.finish = FinishReason::cancelled;
            return out;
        }
        out.finish = FinishReason::stop;
        return out;
    }

  private:
    ModelConfig cfg_{};
    LiveStats stats_{};
    int vocab_ = 0;
    int32_t eos_ = 2;
    std::vector<int32_t> reply_;
};

void test_issue462_short_text_then_large_image_regression(AuditReport& rep) {
    const fs::path fixtures = seppia::test::golden_path("vision/fixtures");
    const std::string med_uri =
        "data:image/png;base64," + to_base64(read_file_bytes(fixtures / "medium_720x680.png"));
    const std::string strip_uri =
        "data:image/png;base64," + to_base64(read_file_bytes(fixtures / "strip_40x1240.png"));

    serve::ModelSpec spec{};
    spec.id = "nemochonk-vision";
    spec.max_model_len = 16384;
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 1;
    serve::ModelRouter router({spec}, ropts, [](const serve::ModelSpec&) -> serve::LoadedModel {
        text::ChatFormat fmt = test::make_nemochonk_chat_format();
        auto eng = std::make_unique<Issue462VisionContractEngine>(fmt);
        return serve::LoadedModel{std::move(eng), std::move(fmt)};
    });
    SEPPIA_TEST_CHECK(router.load("nemochonk-vision").ok());

    serve::ServerOptions opts{};
    opts.model_id = "nemochonk-vision";
    opts.max_model_len = 16384;
    opts.images.enabled = true;
    opts.images.max_images = 8;
    opts.images.limits.max_tokens = 4096;
    opts.images.max_total_tokens = 8192;

    serve::Server server(router, opts);
    server.bind("127.0.0.1", 0);
    server.start();
    const int port = server.port();
    SEPPIA_TEST_CHECK(port > 0);
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(5, 0);
    const httplib::Headers hdrs = {{"Expect", ""}};

    const Json text_req = {
        {"model", "nemochonk-vision"},
        {"max_tokens", 8},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
    };
    const auto r1 = cli.Post("/v1/chat/completions", hdrs, text_req.dump(), "application/json");
    rep.check("issue462_turn1_short_text_200", r1 && r1->status == 200);

    for (const auto& [label, uri] :
         std::array<std::pair<const char*, std::string>, 2>{
             {{"medium_720x680", med_uri}, {"strip_40x1240", strip_uri}}}) {
        const Json img_req = {
            {"model", "nemochonk-vision"},
            {"max_tokens", 8},
            {"messages",
             {{{"role", "user"},
               {"content",
                {{{"type", "text"}, {"text", "describe"}},
                 {{"type", "image_url"}, {"image_url", {{"url", uri}}}}}}}}},
        };
        const auto r = cli.Post("/v1/chat/completions", hdrs, img_req.dump(), "application/json");
        rep.check("issue462_image_after_32tok_chunk_cap_200", r && r->status == 200,
                  std::string(label) + " status=" + (r ? std::to_string(r->status) : "null") +
                      (r ? (" body=" + r->body.substr(0, 120)) : ""));
    }

    server.stop();
}

void test_seam3_effective_image_options_matrix(AuditReport& rep) {
    class Seam3Engine final : public Engine {
      public:
        Seam3Engine(bool vision, bool sliced, int chunk_tok, image::GridSpec g)
            : vision_(vision), sliced_(sliced), chunk_(chunk_tok), grid_(g) {}

        int max_ctx_tokens() const noexcept override { return 8192; }
        std::string_view model_id() const noexcept override { return "seam3"; }
        bool has_vision() const noexcept override { return vision_; }
        bool supports_sliced_vision() const noexcept override { return sliced_; }
        image::GridSpec vision_grid() const noexcept override { return grid_; }
        LiveStats live_stats() const noexcept override {
            LiveStats ls{};
            ls.prefill_chunk_tokens = chunk_;
            return ls;
        }
        GenerateStats generate(
            const Prompt&, int, const Sampling&, std::span<const int32_t>,
            const std::function<bool(std::span<const int32_t>)>&, CancelToken,
            const std::function<void(int, int)>&,
            const std::function<void(std::span<const TokenLogprob>)>&,
            const std::function<void(int, int)>&) override {
            return {};
        }

      private:
        bool vision_ = false;
        bool sliced_ = false;
        int chunk_ = 0;
        image::GridSpec grid_{};
    };

    serve::ImageOptions base{};
    base.enabled = true;
    base.limits.max_tokens = 2048;
    base.max_total_tokens = 4096;

    const image::GridSpec nemo_grid = models::nemochonk::vision_grid_spec();
    Seam3Engine no_vis(false, false, 32, nemo_grid);
    rep.check("seam3_disabled_when_engine_no_vision",
              !serve::effective_image_options(base, no_vis).enabled);

    Seam3Engine sliced_small_chunk(true, true, 32, nemo_grid);
    const serve::ImageOptions opt_sliced = serve::effective_image_options(base, sliced_small_chunk);
    rep.check("seam3_sliced_bypasses_small_chunk_clamp",
              opt_sliced.enabled && opt_sliced.limits.max_tokens == 2048);

    Seam3Engine unsliced_small_chunk(true, false, 128, nemo_grid);
    const serve::ImageOptions opt_unsliced =
        serve::effective_image_options(base, unsliced_small_chunk);
    rep.check("seam3_unsliced_clamps_to_chunk",
              opt_unsliced.enabled && opt_unsliced.limits.max_tokens <= 128);
}

}  // namespace

int main() {
    return seppia::test::run("vision_matrix_and_edges", [] {
        AuditReport rep;
        test_geometry_and_ceiling_matrix_1200_cells(rep);
        test_pixel_decodes_alpha_exif_and_unhappy_paths(rep);
        test_issue462_short_text_then_large_image_regression(rep);
        test_seam3_effective_image_options_matrix(rep);
        rep.print();
        SEPPIA_TEST_EQ(rep.failures, 0);
    });
}
