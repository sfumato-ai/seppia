#include "core/log.h"
#include "engine/kv_pool.h"
#include "engine/loop.h"
#include "engine/plan.h"
#include "image/image.h"
#include "inkling2_chat_fixture.h"
#include "models/deepseek/prompt.h"
#include "models/muse_glimmer/prompt.h"
#include "models/qwen35/prompt.h"
#include "nemochonk_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve/chat.h"
#include "serve/http.h"
#include "serve/media.h"
#include "serve/openai.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using OJson = serve::Json;

std::vector<uint8_t> make_bmp_bytes(int width_px, int height_px, uint8_t r, uint8_t g, uint8_t b,
                                    uint8_t corner_delta = 0) {
    const int row_bytes = width_px * 3;
    const int row_stride = (row_bytes + 3) & ~3;
    const uint32_t pixel_bytes = static_cast<uint32_t>(row_stride) * static_cast<uint32_t>(height_px);
    const uint32_t file_bytes = 54u + pixel_bytes;
    std::vector<uint8_t> out(file_bytes, 0);
    auto put16 = [&](std::size_t off, uint16_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto put32 = [&](std::size_t off, uint32_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    out[0] = 'B';
    out[1] = 'M';
    put32(2, file_bytes);
    put32(10, 54u);
    put32(14, 40u);
    put32(18, static_cast<uint32_t>(width_px));
    put32(22, static_cast<uint32_t>(height_px));
    put16(26, 1u);
    put16(28, 24u);
    put32(34, pixel_bytes);
    for (int y = 0; y < height_px; ++y) {
        for (int x = 0; x < width_px; ++x) {
            const std::size_t off = 54u + static_cast<std::size_t>(y) * static_cast<std::size_t>(row_stride) +
                                    static_cast<std::size_t>(x) * 3u;
            const uint8_t d = (x == 0 && y == 0) ? corner_delta : 0;
            out[off + 0] = static_cast<uint8_t>(b ^ d);
            out[off + 1] = g;
            out[off + 2] = r;
        }
    }
    return out;
}

std::string encode_base64(std::span<const uint8_t> bytes) {
    static constexpr char k_alpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    std::size_t i = 0;
    for (; i + 2u < bytes.size(); i += 3u) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1u]) << 8) |
                           unsigned(bytes[i + 2u]);
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], k_alpha[(v >> 6) & 63], k_alpha[v & 63]};
    }
    if (i + 1u == bytes.size()) {
        const unsigned v = unsigned(bytes[i]) << 16;
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], '=', '='};
    } else if (i + 2u == bytes.size()) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1u]) << 8);
        out += {k_alpha[v >> 18], k_alpha[(v >> 12) & 63], k_alpha[(v >> 6) & 63], '='};
    }
    return out;
}

std::string make_bmp_data_uri(int width_px, int height_px, uint8_t r, uint8_t g, uint8_t b,
                              uint8_t corner_delta = 0) {
    const std::vector<uint8_t> bmp = make_bmp_bytes(width_px, height_px, r, g, b, corner_delta);
    return "data:image/bmp;base64," + encode_base64(bmp);
}

OJson image_url_part(const std::string& uri) {
    return OJson{{"type", "image_url"}, {"image_url", OJson{{"url", uri}}}};
}

OJson text_part(std::string_view text) {
    return OJson{{"type", "text"}, {"text", std::string(text)}};
}

text::ChatFormat make_muse_glimmer_test_format() {
    static constexpr std::array<std::string_view, 12> k_specials = {
        models::muse_glimmer::k_start_token,
        models::muse_glimmer::k_message_token,
        models::muse_glimmer::k_eom_token,
        models::muse_glimmer::k_eos_token,
        models::muse_glimmer::k_eot_token,
        models::muse_glimmer::k_image_token,
        "<|image_start|>",
        "<|image_end|>",
        models::muse_glimmer::k_bos_token,
        models::muse_glimmer::k_video_token,
        "<|reserved_1|>",
        "<|reserved_2|>",
    };
    static constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}<|start|>system<|message|>{{ m.content }}<|eom|>"
        "{%- elif m.role == 'user' -%}<|start|>user<|message|>"
        "{%- if m.content is string -%}{{ m.content }}"
        "{%- else -%}{%- for p in m.content -%}"
        "{%- if p.type == 'text' -%}{{ p.text }}"
        "{%- elif p.type == 'image_url' -%}<|patch|>"
        "{%- endif -%}{%- endfor -%}{%- endif -%}<|eom|>"
        "{%- elif m.role == 'assistant' -%}<|start|>assistant<|message|>{{ m.content }}<|eom|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|start|>assistant<|message|>{%- endif -%}";
    return test::make_chat_format(k_specials, k_tmpl, models::muse_glimmer::chat_dialect());
}

text::ChatFormat make_qwen35_test_format() {
    static constexpr std::array<std::string_view, 10> k_specials = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<tool_call>",   "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
    };
    const text::ChatDialect& d = models::qwen35::chat_dialect();
    return test::make_chat_format(k_specials, d.fallback_template, d);
}

text::ChatFormat make_deepseek_test_format() {
    static constexpr std::array<std::string_view, 12> k_specials = {
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
        "<｜User｜>",              "<｜Assistant｜>",
        "<think>",                 "</think>",
        "<｜DSML｜function_calls>", "</｜DSML｜function_calls>",
        "<｜DSML｜function_response>", "</｜DSML｜function_response>",
        "<｜image｜>",             "<｜pad｜>",
    };
    const text::ChatDialect& d = models::deepseek::chat_dialect();
    return test::make_chat_format(k_specials, d.fallback_template, d);
}

class SnapFakeRuntime final : public models::Model {
  public:
    explicit SnapFakeRuntime(models::BatchSpec spec, image::GridSpec grid, int max_ctx = 16384)
        : spec_(spec), grid_(grid), max_ctx_(max_ctx) {
        cfg_ = ModelConfig::inkling2_mini();
        cfg_.vocab_size = 1024;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x540540ULL; }
    std::string_view family_name() const noexcept override { return "snap_fake"; }
    std::string_view default_model_id() const noexcept override { return "snap-fake"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    void clamp_max_ctx_tokens(int) override {}
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return true; }
    image::GridSpec vision_grid() const noexcept override { return grid_; }
    bool supports_sliced_vision() const noexcept override { return allow_sliced_vision; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    void clear_caches() override {}
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
    void init_batch_pool(const models::PoolConfig& cfg) override {
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        slot_pos_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), 0);
    }
    int grow_kv_pages(int target_pages, int = 0) override {
        spec_.mapped_kv_pages = std::min(spec_.max_kv_pages, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    int shrink_kv_pages(int target_pages, bool = false) override {
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    void reset_state() override { std::fill(slot_pos_.begin(), slot_pos_.end(), 0); }
    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_pos_.size()) {
            slot_pos_[static_cast<std::size_t>(slot_id)] = 0;
        }
    }
    void recover() override {}
    void set_slot_pages(int32_t, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        const auto idx = [&](models::SlotRef ref) -> std::size_t {
            return static_cast<std::size_t>(ref.kind == models::SlotKind::checkpoint
                                                ? spec_.max_slots + ref.id
                                                : ref.id);
        };
        const std::size_t di = idx(dst);
        const std::size_t si = idx(src);
        if (di < slot_pos_.size() && si < slot_pos_.size()) {
            slot_pos_[di] = slot_pos_[si];
            if (dst.kind == models::SlotKind::checkpoint) {
                saved_splits.push_back(slot_pos_[si]);
            }
        }
    }
    void copy_kv_pages(std::span<const int32_t>, std::span<const int32_t>) override {}
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        prefill_chunks.emplace_back(req.start_pos, req.total_seq_tokens);
        if (!allow_sliced_vision) {
            for (const PromptImage& img : req.images) {
                const int img_end = img.token_pos + grid_.tokens(img.height_px, img.width_px);
                SEPPIA_TEST_CHECK(img.token_pos >= req.start_pos && img_end <= req.total_seq_tokens);
            }
        }
        if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_pos_.size()) {
            slot_pos_[static_cast<std::size_t>(req.slot_id)] = req.total_seq_tokens;
        }
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? dummy_logits_.data() : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
            .cancelled = false,
        };
    }
    models::SlotSampleResult sample_slot_logits(int32_t, const models::SlotSampling&,
                                                const uint32_t*, int) override {
        return models::SlotSampleResult{42, models::SlotError::none, std::nullopt};
    }
    models::BatchResult step_batch(const models::BatchRequest& req) override {
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 42);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
            .logprobs = {},
            .verified_taps_bf16_dev = nullptr,
            .tap_row_stride_elems = 0,
            .logits_dev = dummy_logits_.data(),
            .logits_row_stride_elems = cfg_.vocab_size,
            .was_graph_capture = false,
        };
    }
    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return dummy_logits_.data(); }
    const float* run_step_eager(int) override { return dummy_logits_.data(); }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return dummy_logits_.data(); }
    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>,
                                      const models::SpecRoundHook*) override {
        return {};
    }
    void copy_logits_to_host(const float*, std::span<float> out_host) const override {
        std::fill(out_host.begin(), out_host.end(), 0.0f);
    }

    bool allow_sliced_vision = false;
    std::vector<int> saved_splits;
    std::vector<std::pair<int, int>> prefill_chunks;

  private:
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    weights::edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    image::GridSpec grid_{};
    int max_ctx_ = 16384;
    std::array<int, 1> widths_{1};
    std::array<float, 16> dummy_logits_{};
    std::vector<int> slot_pos_;
    std::vector<int32_t> sampled_out_;
    std::vector<int> accepted_out_;
    std::vector<models::SlotError> errors_out_;
};

void seal_and_checkpoint(KvPool& pool, int32_t slot_id, std::span<const int32_t> tokens,
                         std::span<const tier::ImageDigest> digests,
                         std::span<const int> splits) {
    const int page_tokens = pool.config().page_tokens;
    const int total_pages = static_cast<int>((tokens.size() + static_cast<std::size_t>(page_tokens) - 1u) /
                                             static_cast<std::size_t>(page_tokens));
    const int cur_pages = static_cast<int>(pool.slot_pages(slot_id).size());
    if (total_pages > cur_pages) {
        std::vector<int32_t> added;
        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(slot_id, total_pages - cur_pages, added));
    }
    (void)pool.seal_pages(slot_id, tokens, digests, false);
    for (const int raw_split : splits) {
        const int aligned = (raw_split / page_tokens) * page_tokens;
        if (aligned < page_tokens || aligned >= static_cast<int>(tokens.size())) continue;
        const std::span<const int32_t> prefix(tokens.data(), static_cast<std::size_t>(aligned));
        const auto ck = pool.attach_checkpoint(slot_id, prefix, digests, false, false);
        SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
    }
}

void test_multiturn_vision_prefix_splits_and_kv_match() {
    const std::string img_a = make_bmp_data_uri(160, 160, 220, 40, 30, 0);
    const std::string img_a_mutated = make_bmp_data_uri(160, 160, 220, 40, 30, 1);
    const std::string img_b = make_bmp_data_uri(160, 160, 20, 180, 60, 0);
    const std::string img_c = make_bmp_data_uri(160, 160, 30, 50, 230, 0);

    serve::ImageOptions img_opts{};
    img_opts.enabled = true;
    img_opts.limits.tile_px = 40;
    img_opts.limits.grid = image::GridSpec{.tile_px = 40};

    serve::ImageCache cache(serve::ImageCacheConfig{.enabled = true, .max_entries = 64, .max_bytes = 64u << 20});

    struct FamilyCase {
        const char* name;
        text::ChatFormat fmt;
        bool has_wrapper_tokens;
    };
    std::vector<FamilyCase> families;
    families.push_back({"qwen4", test::make_qwen4_chat_format(), false});
    families.push_back({"qwen35", make_qwen35_test_format(), false});
    families.push_back({"nemochonk", test::make_nemochonk_chat_format(), false});
    families.push_back({"inkling2", test::make_inkling2_test_format(), false});
    families.push_back({"deepseek", make_deepseek_test_format(), false});
    families.push_back({"muse_glimmer", make_muse_glimmer_test_format(), true});

    for (const FamilyCase& fam : families) {
        const OJson m0 = {
            {"role", "user"},
            {"content",
             OJson::array({text_part("Describe the primary object in this photograph carefully."),
                           image_url_part(img_a)})},
        };
        const OJson m1 = {
            {"role", "assistant"},
            {"content", "It is a bright red square tile with uniform saturation."},
        };
        const OJson m2 = {
            {"role", "user"},
            {"content", "Now summarize the color and geometry in one short sentence please."},
        };
        const OJson m3 = {
            {"role", "assistant"},
            {"content", "A uniform crimson square spanning the full frame."},
        };
        const OJson m4 = {
            {"role", "user"},
            {"content",
             OJson::array({image_url_part(img_b), image_url_part(img_c),
                           text_part("Compare these two adjacent images side by side.")})},
        };
        const OJson m5 = {
            {"role", "assistant"},
            {"content", "The first image is green and the second image is blue."},
        };
        const OJson m6 = {
            {"role", "user"},
            {"content", "Which of the three images had the warmest hue?"},
        };

        auto parse_turn = [&](const OJson& msgs, const serve::CacheBreakpointPlan* plan = nullptr) {
            const OJson body{
                {"model", "test-vision"},
                {"messages", msgs},
                {"enable_thinking", false},
            };
            serve::ParseOptions opts{};
            opts.cache_plan = plan;
            opts.image_cache = &cache;
            return serve::parse_request(body, fam.fmt, 16384, Sampling{}, img_opts, opts);
        };

        const serve::ChatRequest t1 = parse_turn(OJson::array({m0}));
        const serve::ChatRequest t2 = parse_turn(OJson::array({m0, m1, m2}));
        const serve::ChatRequest t3 = parse_turn(OJson::array({m0, m1, m2, m3, m4}));
        const serve::ChatRequest t4 = parse_turn(OJson::array({m0, m1, m2, m3, m4, m5, m6}));

        SEPPIA_TEST_EQ(t1.images.size(), std::size_t{1});
        SEPPIA_TEST_EQ(t2.images.size(), std::size_t{1});
        SEPPIA_TEST_EQ(t3.images.size(), std::size_t{3});
        SEPPIA_TEST_EQ(t4.images.size(), std::size_t{3});

        if (fam.has_wrapper_tokens) {
            SEPPIA_TEST_CHECK(t1.images[0].token_pos > 0);
            SEPPIA_TEST_EQ(t1.prompt_ids[static_cast<std::size_t>(t1.images[0].token_pos - 1)],
                           fam.fmt.image_start_id());
            const int end_pos = t1.images[0].token_pos +
                                img_opts.limits.grid.tokens(t1.images[0].height_px, t1.images[0].width_px);
            SEPPIA_TEST_EQ(t1.prompt_ids[static_cast<std::size_t>(end_pos)], fam.fmt.image_end_id());
        }

        for (const serve::ChatRequest* req : {&t1, &t2, &t3, &t4}) {
            Prompt p{};
            p.ids = req->prompt_ids;
            p.images = req->images;
            plan::validate(p, 16, Sampling{}, 16384, 2048, true, img_opts.limits.grid, false, false);
        }

        serve::CacheBreakpointPlan bp{};
        bp.message_indices = {0, 1, 3, 5};
        bp.count = 4;
        const serve::ChatRequest t4_bp = parse_turn(OJson::array({m0, m1, m2, m3, m4, m5, m6}), &bp);
        SEPPIA_TEST_EQ(t4_bp.checkpoint_split_count, 4);
        for (int i = 0; i < 4; ++i) {
            const int sp = t4_bp.checkpoint_splits[static_cast<std::size_t>(i)];
            SEPPIA_TEST_CHECK(sp > 0 && static_cast<std::size_t>(sp) < t4_bp.prompt_ids.size());
            if (i > 0) {
                SEPPIA_TEST_CHECK(sp > t4_bp.checkpoint_splits[static_cast<std::size_t>(i - 1)]);
            }
        }
        const int img1_end =
            t4_bp.images[0].token_pos + img_opts.limits.grid.tokens(t4_bp.images[0].height_px, t4_bp.images[0].width_px);
        const int img3_end =
            t4_bp.images[2].token_pos + img_opts.limits.grid.tokens(t4_bp.images[2].height_px, t4_bp.images[2].width_px);
        SEPPIA_TEST_CHECK(t4_bp.checkpoint_splits[0] >= img1_end);
        SEPPIA_TEST_CHECK(t4_bp.checkpoint_splits[1] > t4_bp.checkpoint_splits[0]);
        SEPPIA_TEST_CHECK(t4_bp.checkpoint_splits[2] < t4_bp.images[1].token_pos);
        SEPPIA_TEST_CHECK(t4_bp.checkpoint_splits[3] >= img3_end);

        SEPPIA_TEST_CHECK(t2.checkpoint_split_count >= 1);
        SEPPIA_TEST_CHECK(t3.checkpoint_split_count >= 1);
        SEPPIA_TEST_CHECK(t4.checkpoint_split_count >= 1);
        SEPPIA_TEST_CHECK(t2.checkpoint_splits[0] >= img1_end);
        SEPPIA_TEST_CHECK(t3.checkpoint_splits[0] >= t2.checkpoint_splits[0]);
        SEPPIA_TEST_CHECK(t4.checkpoint_splits[0] >= img3_end);

        SEPPIA_TEST_CHECK(std::equal(
            t4_bp.prompt_ids.begin(),
            t4_bp.prompt_ids.begin() + static_cast<std::ptrdiff_t>(t4_bp.checkpoint_splits[0]),
            t1.prompt_ids.begin()));
        SEPPIA_TEST_CHECK(std::equal(
            t4_bp.prompt_ids.begin(),
            t4_bp.prompt_ids.begin() + static_cast<std::ptrdiff_t>(t4_bp.checkpoint_splits[1]),
            t2.prompt_ids.begin()));
        SEPPIA_TEST_CHECK(std::equal(
            t4_bp.prompt_ids.begin(),
            t4_bp.prompt_ids.begin() + static_cast<std::ptrdiff_t>(t4_bp.checkpoint_splits[2]),
            t3.prompt_ids.begin()));

        for (const models::BranchMode mode : {models::BranchMode::any_page, models::BranchMode::checkpointed}) {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 2;
            cfg.reserved_max_pages = 256;
            cfg.mapped_pages = 256;
            cfg.checkpoint_slots = (mode == models::BranchMode::checkpointed) ? 8 : 0;
            cfg.branch_mode = mode;
            KvPool pool(cfg);

            const auto dig_t2 = compute_image_digests(t2.images, img_opts.limits.grid);
            const auto dig_t3 = compute_image_digests(t3.images, img_opts.limits.grid);
            const auto dig_t4 = compute_image_digests(t4.images, img_opts.limits.grid);

            for (std::size_t i = 0; i < t4.images.size(); ++i) {
                SEPPIA_TEST_CHECK(t4.images[i].cached_digest.valid);
                PromptImage uncached = t4.images[i];
                uncached.cached_digest = {};
                const auto fresh = compute_image_digests(std::span<const PromptImage>(&uncached, 1),
                                                         img_opts.limits.grid);
                SEPPIA_TEST_CHECK(fresh[0] == dig_t4[i]);
                const image::GridSpec alt_grid{.tile_px = 32};
                const auto alt_cached = compute_image_digests(
                    std::span<const PromptImage>(&t4.images[i], 1), alt_grid);
                const auto alt_fresh = compute_image_digests(
                    std::span<const PromptImage>(&uncached, 1), alt_grid);
                SEPPIA_TEST_CHECK(alt_cached[0] == alt_fresh[0]);
            }

            const int32_t s_t2 = pool.admit_slot(1, KvMatchResult{}, 1);
            SEPPIA_TEST_CHECK(s_t2 >= 0);
            const std::array<int, 2> t2_splits = {t2.checkpoint_splits[0], t4_bp.checkpoint_splits[1]};
            seal_and_checkpoint(
                pool, s_t2, t2.prompt_ids, dig_t2,
                mode == models::BranchMode::checkpointed ? std::span<const int>(t2_splits)
                                                         : std::span<const int>{});
            pool.release_slot(s_t2);

            const KvMatchResult m_t3 = pool.match_prefix(t3.prompt_ids, dig_t3);
            const int expected_t2_aligned = (t2.checkpoint_splits[0] / 16) * 16;
            SEPPIA_TEST_CHECK(m_t3.reused_tokens >= expected_t2_aligned);

            const int32_t s_t3 = pool.admit_slot(2, m_t3, 1);
            SEPPIA_TEST_CHECK(s_t3 >= 0);
            const std::array<int, 2> t3_splits = {t3.checkpoint_splits[0], t4_bp.checkpoint_splits[2]};
            seal_and_checkpoint(
                pool, s_t3, t3.prompt_ids, dig_t3,
                mode == models::BranchMode::checkpointed ? std::span<const int>(t3_splits)
                                                         : std::span<const int>{});
            pool.release_slot(s_t3);

            const KvMatchResult m_t4 = pool.match_prefix(t4.prompt_ids, dig_t4);
            const int expected_t3_aligned = (t3.checkpoint_splits[0] / 16) * 16;
            SEPPIA_TEST_CHECK(m_t4.reused_tokens >= expected_t3_aligned);

            const OJson m0_mut = {
                {"role", "user"},
                {"content",
                 OJson::array({text_part("Describe the primary object in this photograph carefully."),
                               image_url_part(img_a_mutated)})},
            };
            const serve::ChatRequest t4_mut =
                parse_turn(OJson::array({m0_mut, m1, m2, m3, m4, m5, m6}));
            SEPPIA_TEST_EQ(t4_mut.prompt_ids.size(), t4.prompt_ids.size());
            SEPPIA_TEST_EQ(t4_mut.images[0].token_pos, t4.images[0].token_pos);
            const auto dig_mut = compute_image_digests(t4_mut.images, img_opts.limits.grid);
            SEPPIA_TEST_CHECK(!(dig_mut[0] == dig_t4[0]));

            const KvMatchResult m_mut = pool.match_prefix(t4_mut.prompt_ids, dig_mut);
            const int img0_page_start = (t4_mut.images[0].token_pos / 16) * 16;
            SEPPIA_TEST_CHECK(m_mut.reused_tokens <= img0_page_start);
        }

        const OJson m_start = {
            {"role", "user"},
            {"content", OJson::array({image_url_part(img_a), text_part("image at start")})},
        };
        const OJson m_end = {
            {"role", "user"},
            {"content", OJson::array({text_part("image at end"), image_url_part(img_b)})},
        };
        const OJson m_adj = {
            {"role", "user"},
            {"content", OJson::array({image_url_part(img_a), image_url_part(img_b)})},
        };
        const serve::ChatRequest edge_req =
            parse_turn(OJson::array({m_start, m1, m_end, m3, m_adj, m5, m6}), &bp);
        SEPPIA_TEST_EQ(edge_req.images.size(), std::size_t{4});
        SEPPIA_TEST_EQ(edge_req.checkpoint_split_count, 4);
        SEPPIA_TEST_CHECK(edge_req.images[2].token_pos < edge_req.images[3].token_pos);
    }
    std::fprintf(stderr, "[PASS] test_multiturn_vision_prefix_splits_and_kv_match\n");
}

void test_plan_prefill_split_snapping_matrix() {
    const image::GridSpec grid{.tile_px = 40};
    auto rgb_160 = std::make_shared<const std::vector<uint8_t>>(std::size_t{160} * 160 * 3, 100);
    auto rgb_320 = std::make_shared<const std::vector<uint8_t>>(std::size_t{320} * 320 * 3, 120);
    auto rgb_640 = std::make_shared<const std::vector<uint8_t>>(std::size_t{640} * 640 * 3, 140);
    SEPPIA_TEST_EQ(grid.tokens(160, 160), 16);
    SEPPIA_TEST_EQ(grid.tokens(320, 320), 64);
    SEPPIA_TEST_EQ(grid.tokens(640, 640), 256);

    {
        const std::array<PromptImage, 1> imgs{
            PromptImage{.token_pos = 100, .height_px = 640, .width_px = 640, .rgb = rgb_640}};
        SEPPIA_TEST_EQ(plan::snap_split_before_images(80, 16, imgs, grid, false), 80);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(96, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(100, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(112, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(224, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(355, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(356, 16, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(368, 16, imgs, grid, false), 368);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(224, 16, imgs, grid, true), 224);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(224, 32, imgs, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(224, 64, imgs, grid, false), 64);
    }

    {
        const std::array<PromptImage, 1> aligned_img{
            PromptImage{.token_pos = 96, .height_px = 320, .width_px = 320, .rgb = rgb_320}};
        SEPPIA_TEST_EQ(plan::snap_split_before_images(96, 16, aligned_img, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(97, 16, aligned_img, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(112, 16, aligned_img, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(159, 16, aligned_img, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(160, 16, aligned_img, grid, false), 160);
    }

    {
        const std::array<PromptImage, 2> back_to_back_unaligned{
            PromptImage{.token_pos = 100, .height_px = 320, .width_px = 320, .rgb = rgb_320},
            PromptImage{.token_pos = 166, .height_px = 320, .width_px = 320, .rgb = rgb_320},
        };
        SEPPIA_TEST_EQ(plan::snap_split_before_images(208, 16, back_to_back_unaligned, grid, false), 96);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(240, 16, back_to_back_unaligned, grid, false), 240);

        const std::array<PromptImage, 2> back_to_back_aligned{
            PromptImage{.token_pos = 96, .height_px = 320, .width_px = 320, .rgb = rgb_320},
            PromptImage{.token_pos = 160, .height_px = 320, .width_px = 320, .rgb = rgb_320},
        };
        SEPPIA_TEST_EQ(plan::snap_split_before_images(208, 16, back_to_back_aligned, grid, false), 160);
        SEPPIA_TEST_EQ(plan::snap_split_before_images(144, 16, back_to_back_aligned, grid, false), 96);
    }

    {
        const std::array<PromptImage, 1> near_zero{
            PromptImage{.token_pos = 10, .height_px = 640, .width_px = 640, .rgb = rgb_640}};
        SEPPIA_TEST_EQ(plan::snap_split_before_images(200, 16, near_zero, grid, false), 0);
    }

    auto run_loop_case = [&](int prompt_len, std::span<const PromptImage> imgs,
                             std::array<int, 4> splits, int split_count, bool allow_sliced,
                             int prefill_chunk = 2048, int max_new_tokens = 2) {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 1024;
        spec.mapped_kv_pages = 1024;
        spec.checkpoint_slots = 4;

        SnapFakeRuntime rt(spec, grid, 16384);
        rt.allow_sliced_vision = allow_sliced;
        rt.init_batch_pool({2, 1024, 1024, 4, 0});

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = prefill_chunk;
        engine::Loop loop(rt, nullptr, nullptr, cfg);

        std::vector<int32_t> ids(static_cast<std::size_t>(prompt_len));
        for (int i = 0; i < prompt_len; ++i) ids[static_cast<std::size_t>(i)] = 10 + (i % 900);
        for (const PromptImage& im : imgs) {
            const int n = grid.tokens(im.height_px, im.width_px);
            for (int k = 0; k < n; ++k) {
                ids[static_cast<std::size_t>(im.token_pos + k)] = -1000 - k;
            }
        }
        Prompt p{};
        p.ids = ids;
        p.images = imgs;
        p.checkpoint_splits = splits;
        p.checkpoint_split_count = split_count;

        const GenerateStats st = loop.generate(
            p, max_new_tokens, Sampling{}, {}, [](std::span<const int32_t>) { return true; },
            CancelToken{}, nullptr, nullptr, nullptr);
        return std::tuple{rt.saved_splits, rt.prefill_chunks, st, ids};
    };

    {
        const std::array<PromptImage, 1> imgs{
            PromptImage{.token_pos = 200, .height_px = 640, .width_px = 640, .rgb = rgb_640}};
        auto [saved, chunks, st, ids] = run_loop_case(600, imgs, {256, 0, 0, 0}, 1, false);
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 192) != saved.end());
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 256) == saved.end());

        auto [saved_dup, chunks_dup, st_dup, ids_dup] =
            run_loop_case(600, imgs, {224, 288, 352, 0}, 3, false);
        SEPPIA_TEST_EQ(std::count(saved_dup.begin(), saved_dup.end(), 192), 1);

        auto [saved_sliced, chunks_sliced, st_sliced, ids_sliced] =
            run_loop_case(600, imgs, {256, 0, 0, 0}, 1, true);
        SEPPIA_TEST_CHECK(std::find(saved_sliced.begin(), saved_sliced.end(), 256) !=
                          saved_sliced.end());
    }

    {
        const std::array<PromptImage, 2> imgs{
            PromptImage{.token_pos = 200, .height_px = 320, .width_px = 320, .rgb = rgb_320},
            PromptImage{.token_pos = 266, .height_px = 320, .width_px = 320, .rgb = rgb_320},
        };
        auto [saved, chunks, st, ids] = run_loop_case(500, imgs, {304, 0, 0, 0}, 1, false);
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 192) != saved.end());
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 256) == saved.end());
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 304) == saved.end());
    }

    {
        const std::array<PromptImage, 1> trailing_img{
            PromptImage{.token_pos = 200, .height_px = 320, .width_px = 320, .rgb = rgb_320}};
        auto [saved, chunks, st, ids] = run_loop_case(268, trailing_img, {0, 0, 0, 0}, 0, false);
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 192) != saved.end());
    }

    {
        const std::array<PromptImage, 1> early_img{
            PromptImage{.token_pos = 12, .height_px = 320, .width_px = 320, .rgb = rgb_320}};
        auto [saved, chunks, st, ids] = run_loop_case(200, early_img, {48, 0, 0, 0}, 1, false);
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 0) == saved.end());
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 48) == saved.end());
    }

    {
        const std::array<PromptImage, 1> ladder_img{
            PromptImage{.token_pos = 3900, .height_px = 640, .width_px = 640, .rgb = rgb_640}};
        auto [saved, chunks, st, ids] =
            run_loop_case(10000, ladder_img, {0, 0, 0, 0}, 0, false, 4096, 2);
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 3888) != saved.end());
        SEPPIA_TEST_CHECK(std::find(saved.begin(), saved.end(), 4096) == saved.end());
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 256;
        spec.mapped_kv_pages = 256;
        spec.checkpoint_slots = 4;

        SnapFakeRuntime rt(spec, grid, 4096);
        rt.allow_sliced_vision = false;
        rt.init_batch_pool({2, 256, 256, 4, 0});
        engine::Loop loop(rt, nullptr, nullptr, engine::LoopConfig{.prefill_chunk_tokens = 1024});

        const std::array<PromptImage, 1> img1{
            PromptImage{.token_pos = 200, .height_px = 320, .width_px = 320, .rgb = rgb_320}};
        std::vector<int32_t> ids1(268);
        for (int i = 0; i < 268; ++i) ids1[static_cast<std::size_t>(i)] = 100 + i;
        for (int k = 0; k < 64; ++k) ids1[static_cast<std::size_t>(200 + k)] = -500 - k;
        Prompt p1{};
        p1.ids = ids1;
        p1.images = img1;
        p1.checkpoint_splits = {256, 0, 0, 0};
        p1.checkpoint_split_count = 1;
        (void)loop.generate(
            p1, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, CancelToken{},
            nullptr, nullptr, nullptr);
        SEPPIA_TEST_CHECK(std::find(rt.saved_splits.begin(), rt.saved_splits.end(), 192) !=
                          rt.saved_splits.end());

        std::vector<int32_t> ids2(ids1.begin(), ids1.begin() + 192);
        for (int i = 0; i < 40; ++i) ids2.push_back(700 + i);
        Prompt p2{};
        p2.ids = ids2;
        const GenerateStats st2 = loop.generate(
            p2, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, CancelToken{},
            nullptr, nullptr, nullptr);
        SEPPIA_TEST_EQ(st2.reused_tokens, 192);
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
    }

    (void)rgb_160;
    std::fprintf(stderr, "[PASS] test_plan_prefill_split_snapping_matrix\n");
}

void test_image_cache_matrix_and_zdr_invariants() {
    image::Limits limits{};
    limits.tile_px = 40;
    limits.grid = image::GridSpec{.tile_px = 40};

    const std::vector<uint8_t> bmp_a = make_bmp_bytes(40, 40, 200, 10, 20, 0);
    const std::vector<uint8_t> bmp_b = make_bmp_bytes(40, 40, 10, 200, 20, 0);
    const std::vector<uint8_t> bmp_c = make_bmp_bytes(40, 40, 10, 20, 200, 0);
    const std::vector<uint8_t> bmp_d = make_bmp_bytes(40, 40, 150, 150, 20, 0);
    const std::string b64_a = encode_base64(bmp_a);
    const std::string uri_a = "data:image/bmp;base64," + b64_a;
    const std::string uri_b = "data:image/bmp;base64," + encode_base64(bmp_b);
    const std::string uri_c = "data:image/bmp;base64," + encode_base64(bmp_c);
    const std::string uri_d = "data:image/bmp;base64," + encode_base64(bmp_d);
    const std::size_t one_rgb_bytes = std::size_t{40} * 40 * 3;

    {
        serve::ImageCache cache(serve::ImageCacheConfig{
            .enabled = true, .max_entries = 3, .max_bytes = std::size_t{64} << 20});

        const serve::CachedImage a1 = cache.decode_data_uri(uri_a, limits);
        const serve::CachedImage a2 = cache.decode_data_uri(uri_a, limits);
        SEPPIA_TEST_EQ(a1.rgb.get(), a2.rgb.get());
        SEPPIA_TEST_EQ(a1.pixel_hash, a2.pixel_hash);
        SEPPIA_TEST_CHECK(a1.digest.valid && a1.digest.sha256 == a2.digest.sha256);

        serve::ImageCacheStats st = cache.stats();
        SEPPIA_TEST_EQ(st.entries, std::size_t{1});
        SEPPIA_TEST_EQ(st.bytes, one_rgb_bytes);
        SEPPIA_TEST_EQ(st.misses, uint64_t{1});
        SEPPIA_TEST_EQ(st.hits, uint64_t{1});

        (void)cache.decode_data_uri(uri_b, limits);
        (void)cache.decode_data_uri(uri_c, limits);
        SEPPIA_TEST_EQ(cache.stats().entries, std::size_t{3});

        const serve::CachedImage a3 = cache.decode_data_uri(uri_a, limits);
        SEPPIA_TEST_EQ(a3.rgb.get(), a1.rgb.get());

        (void)cache.decode_data_uri(uri_d, limits);
        st = cache.stats();
        SEPPIA_TEST_EQ(st.entries, std::size_t{3});
        SEPPIA_TEST_EQ(st.evictions, uint64_t{1});

        const uint64_t hits_before = st.hits;
        (void)cache.decode_data_uri(uri_a, limits);
        (void)cache.decode_data_uri(uri_c, limits);
        (void)cache.decode_data_uri(uri_d, limits);
        SEPPIA_TEST_EQ(cache.stats().hits, hits_before + 3);

        const uint64_t misses_before = cache.stats().misses;
        (void)cache.decode_data_uri(uri_b, limits);
        SEPPIA_TEST_EQ(cache.stats().misses, misses_before + 1);

        const serve::CachedImage raw_b64 = cache.decode_base64(b64_a, limits);
        const serve::CachedImage raw_b64_hit = cache.decode_base64(b64_a, limits);
        SEPPIA_TEST_EQ(raw_b64.rgb.get(), raw_b64_hit.rgb.get());

        const serve::CachedImage raw_bytes = cache.decode_bytes(bmp_a, limits);
        const serve::CachedImage raw_bytes_hit = cache.decode_bytes(bmp_a, limits);
        SEPPIA_TEST_EQ(raw_bytes.rgb.get(), raw_bytes_hit.rgb.get());

        image::Limits alt_limits = limits;
        alt_limits.grid.tile_px = 32;
        alt_limits.tile_px = 32;
        const uint64_t misses_alt = cache.stats().misses;
        const serve::CachedImage alt_img = cache.decode_data_uri(uri_a, alt_limits);
        SEPPIA_TEST_EQ(cache.stats().misses, misses_alt + 1);
        SEPPIA_TEST_CHECK(alt_img.digest.grid.tile_px == 32);

        SEPPIA_TEST_THROWS((void)cache.decode_data_uri("data:image/png;base64,AAAA", limits),
                           image::Error);

        cache.clear();
        SEPPIA_TEST_EQ(cache.stats().entries, std::size_t{0});
        SEPPIA_TEST_EQ(cache.stats().bytes, std::size_t{0});
    }

    {
        serve::ImageCache byte_cache(serve::ImageCacheConfig{
            .enabled = true, .max_entries = 64, .max_bytes = one_rgb_bytes * 2u});
        (void)byte_cache.decode_data_uri(uri_a, limits);
        (void)byte_cache.decode_data_uri(uri_b, limits);
        SEPPIA_TEST_EQ(byte_cache.stats().entries, std::size_t{2});
        SEPPIA_TEST_EQ(byte_cache.stats().bytes, one_rgb_bytes * 2u);

        (void)byte_cache.decode_data_uri(uri_c, limits);
        const serve::ImageCacheStats st = byte_cache.stats();
        SEPPIA_TEST_EQ(st.entries, std::size_t{2});
        SEPPIA_TEST_CHECK(st.bytes <= one_rgb_bytes * 2u);
        SEPPIA_TEST_EQ(st.evictions, uint64_t{1});

        const std::string big_uri = make_bmp_data_uri(80, 80, 50, 60, 70, 0);
        const serve::CachedImage big = byte_cache.decode_data_uri(big_uri, limits);
        SEPPIA_TEST_EQ(big.width_px, 80);
        SEPPIA_TEST_EQ(byte_cache.stats().entries, std::size_t{2});
        SEPPIA_TEST_CHECK(byte_cache.stats().bytes <= one_rgb_bytes * 2u);
    }

    {
        serve::ImageCache zdr_disabled(serve::ImageCacheConfig{
            .enabled = false, .max_entries = 64, .max_bytes = std::size_t{64} << 20});
        SEPPIA_TEST_CHECK(!zdr_disabled.is_enabled());
        (void)zdr_disabled.decode_data_uri(uri_a, limits);
        (void)zdr_disabled.decode_base64(b64_a, limits);
        (void)zdr_disabled.decode_bytes(bmp_a, limits);
        const serve::ImageCacheStats zst = zdr_disabled.stats();
        SEPPIA_TEST_EQ(zst.entries, std::size_t{0});
        SEPPIA_TEST_EQ(zst.bytes, std::size_t{0});
        SEPPIA_TEST_EQ(zst.hits, uint64_t{0});
        SEPPIA_TEST_EQ(zst.bypasses, uint64_t{3});

        serve::ImageCache runtime_zdr(serve::ImageCacheConfig{
            .enabled = true, .max_entries = 64, .max_bytes = std::size_t{64} << 20});
        (void)runtime_zdr.decode_data_uri(uri_a, limits);
        SEPPIA_TEST_EQ(runtime_zdr.stats().entries, std::size_t{1});

        log::set_zdr(true);
        SEPPIA_TEST_CHECK(!runtime_zdr.is_enabled());
        (void)runtime_zdr.decode_data_uri(uri_a, limits);
        const serve::ImageCacheStats rz = runtime_zdr.stats();
        SEPPIA_TEST_EQ(rz.entries, std::size_t{0});
        SEPPIA_TEST_EQ(rz.bytes, std::size_t{0});
        SEPPIA_TEST_EQ(rz.bypasses, uint64_t{1});
        log::set_zdr(false);

        (void)runtime_zdr.decode_data_uri(uri_b, limits);
        SEPPIA_TEST_EQ(runtime_zdr.stats().entries, std::size_t{1});
        runtime_zdr.set_enabled(false);
        SEPPIA_TEST_EQ(runtime_zdr.stats().entries, std::size_t{0});
        SEPPIA_TEST_EQ(runtime_zdr.stats().bytes, std::size_t{0});
    }

    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        serve::ImageOptions img_opts{};
        img_opts.enabled = true;
        img_opts.limits = limits;
        serve::ImageCache cache(serve::ImageCacheConfig{
            .enabled = true, .max_entries = 16, .max_bytes = std::size_t{16} << 20});
        const OJson body{
            {"model", "qwen4"},
            {"cache_prompt", false},
            {"messages", OJson::array({OJson{
                             {"role", "user"},
                             {"content", OJson::array({text_part("no cache"), image_url_part(uri_a)})},
                         }})},
        };
        serve::ParseOptions popts{};
        popts.image_cache = &cache;
        const serve::ChatRequest req = serve::parse_request(body, fmt, 4096, Sampling{}, img_opts, popts);
        SEPPIA_TEST_EQ(req.images.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cache.stats().entries, std::size_t{0});
        SEPPIA_TEST_EQ(cache.stats().bytes, std::size_t{0});
    }

    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        test::ContractConfig cfg = test::make_reply_cfg("vis-m", fmt, "</think>ok<|im_end|>");
        cfg.has_vision = true;
        cfg.vision_grid = image::GridSpec{.tile_px = 40};

        serve::ServerOptions srv_opts{};
        srv_opts.model_id = "vis-m";
        srv_opts.images.enabled = true;
        srv_opts.images.limits = limits;
        srv_opts.admin_api_key = "adm-vis-key";
        srv_opts.separate_admin_listener = true;

        test::TestServer ts(cfg, fmt, srv_opts);
        httplib::Client adm("127.0.0.1", ts.server.admin_port());
        const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-vis-key"}};
        const nlohmann::json vis_req = {
            {"model", "vis-m"},
            {"enable_thinking", false},
            {"messages", nlohmann::json::array({{
                             {"role", "user"},
                             {"content", nlohmann::json::array({
                                             {{"type", "text"}, {"text", "what is this?"}},
                                             {{"type", "image_url"}, {"image_url", {{"url", uri_a}}}},
                                         })},
                         }})},
        };
        (void)test::post_json(ts.cli, "/v1/chat/completions", vis_req, 200);
        const nlohmann::json st1 = test::get_json(adm, "/v1/stats", 200, adm_hdr);
        SEPPIA_TEST_CHECK(st1.contains("image_cache"));
        SEPPIA_TEST_EQ(st1.at("image_cache").at("entries").get<int>(), 1);
        SEPPIA_TEST_EQ(st1.at("image_cache").at("misses").get<int>(), 1);
        SEPPIA_TEST_EQ(st1.at("image_cache").at("hits").get<int>(), 0);

        (void)test::post_json(ts.cli, "/v1/chat/completions", vis_req, 200);
        const nlohmann::json st2 = test::get_json(adm, "/v1/stats", 200, adm_hdr);
        SEPPIA_TEST_EQ(st2.at("image_cache").at("entries").get<int>(), 1);
        SEPPIA_TEST_EQ(st2.at("image_cache").at("hits").get<int>(), 1);

        (void)test::post_json(adm, "/admin/cache/flush", nlohmann::json::object(), 200, adm_hdr);
        const nlohmann::json st3 = test::get_json(adm, "/v1/stats", 200, adm_hdr);
        SEPPIA_TEST_EQ(st3.at("image_cache").at("entries").get<int>(), 0);
        SEPPIA_TEST_EQ(st3.at("image_cache").at("bytes").get<int>(), 0);

        serve::ServerOptions zdr_opts = srv_opts;
        zdr_opts.zdr = true;
        test::TestServer ts_zdr(cfg, fmt, zdr_opts);
        httplib::Client adm_zdr("127.0.0.1", ts_zdr.server.admin_port());
        (void)test::post_json(ts_zdr.cli, "/v1/chat/completions", vis_req, 200);
        const nlohmann::json zdr_st = test::get_json(adm_zdr, "/v1/stats", 200, adm_hdr);
        SEPPIA_TEST_CHECK(!zdr_st.contains("image_cache"));
    }

    {
        constexpr std::size_t k_max_entries = 6;
        constexpr std::size_t k_max_bytes = one_rgb_bytes * 5u;
        serve::ImageCache mt_cache(serve::ImageCacheConfig{
            .enabled = true, .max_entries = k_max_entries, .max_bytes = k_max_bytes});

        std::vector<std::string> uris;
        std::vector<std::string> b64s;
        std::vector<std::vector<uint8_t>> raws;
        std::vector<uint64_t> expected_hashes;
        for (int i = 0; i < 12; ++i) {
            const auto bmp = make_bmp_bytes(40, 40, static_cast<uint8_t>(20 * i),
                                            static_cast<uint8_t>(15 * i + 7),
                                            static_cast<uint8_t>(255 - 10 * i),
                                            static_cast<uint8_t>(i));
            const std::string b64 = encode_base64(bmp);
            const std::string uri = "data:image/bmp;base64," + b64;
            expected_hashes.push_back(image::decode(bmp, limits).hash);
            raws.push_back(bmp);
            b64s.push_back(b64);
            uris.push_back(uri);
        }

        constexpr int k_threads = 8;
        constexpr int k_iters = 40;
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    for (int iter = 0; iter < k_iters; ++iter) {
                        const std::size_t idx = static_cast<std::size_t>((t * 7 + iter * 3) % 12);
                        serve::CachedImage res;
                        if ((iter % 3) == 0) {
                            res = mt_cache.decode_data_uri(uris[idx], limits);
                        } else if ((iter % 3) == 1) {
                            res = mt_cache.decode_base64(b64s[idx], limits);
                        } else {
                            res = mt_cache.decode_bytes(raws[idx], limits);
                        }
                        SEPPIA_TEST_EQ(res.pixel_hash, expected_hashes[idx]);
                        SEPPIA_TEST_CHECK(res.rgb != nullptr && res.rgb->size() == one_rgb_bytes);
                        const serve::ImageCacheStats st = mt_cache.stats();
                        SEPPIA_TEST_CHECK(st.entries <= k_max_entries);
                        SEPPIA_TEST_CHECK(st.bytes <= k_max_bytes);
                        if (t == 0 && iter == 20) mt_cache.clear();
                    }
                } catch (...) {
                    std::lock_guard lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (std::thread& th : workers) th.join();
        if (first_err) std::rethrow_exception(first_err);
        const serve::ImageCacheStats final_st = mt_cache.stats();
        SEPPIA_TEST_CHECK(final_st.entries <= k_max_entries);
        SEPPIA_TEST_CHECK(final_st.bytes <= k_max_bytes);
    }

    std::fprintf(stderr, "[PASS] test_image_cache_matrix_and_zdr_invariants\n");
}

}  // namespace

int main() {
    try {
        test_multiturn_vision_prefix_splits_and_kv_match();
        test_plan_prefill_split_snapping_matrix();
        test_image_cache_matrix_and_zdr_invariants();
        std::fprintf(stderr, "ALL vision_kv_reuse tests PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
