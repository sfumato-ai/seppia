#include "gguf_writer.h"
#include "models/common/reclaim.h"
#include "models/deepseek/vision_layout.h"
#include "models/muse_glimmer/vision_layout.h"
#include "models/nemochonk/vision_layout.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace seppia;
namespace ds = models::deepseek;
namespace mg = models::muse_glimmer;
namespace nc = models::nemochonk;
namespace vh = models::vision_host;

constexpr auto k_max_bytes = std::numeric_limits<std::size_t>::max();
constexpr auto k_max_dim = std::numeric_limits<int>::max();

struct Trace {
    std::size_t live = 0;
    std::size_t peak = 0;

    void allocate(std::size_t bytes) {
        live += bytes;
        if (live > peak) peak = live;
    }

    void grow(std::size_t& bytes, std::size_t needed) {
        if (bytes >= needed) return;
        live -= bytes;
        bytes = needed;
        allocate(bytes);
    }
};

struct Encoder {
    std::size_t scratch = 0;
    std::size_t stage = 0;

    vh::ImageMemory measure_image(int h, int w) const {
        const std::size_t n = static_cast<std::size_t>(h);
        return {n * 17, (9 - n) * 131, vh::growth((n % 3) * 257, scratch),
                vh::growth(static_cast<std::size_t>(w) * 31, stage)};
    }
};

void test_request_order() {
    std::array<PromptImage, 5> batch{};
    for (std::size_t warm : {0u, 256u, 257u, 515u}) {
        for (std::size_t cached : {0u, 31u, 80u}) {
            Encoder encoder{warm, cached};
            for (int pattern = 0; pattern < 32768; ++pattern) {
                std::size_t scratch = warm;
                std::size_t stage = cached;
                Trace trace{warm + cached, warm + cached};
                for (int i = 0; i < 5; ++i) {
                    const int h = 1 + ((pattern >> (3 * i)) & 7);
                    const int w = 1 + h % 4;
                    batch[static_cast<std::size_t>(i)] = PromptImage{0, h, w, {}};
                    trace.grow(stage, 31 * w);
                    trace.grow(scratch, 257 * (h % 3));
                    trace.allocate(h * 17);
                    trace.allocate((9 - h) * 131);
                    trace.live -= (9 - h) * 131;
                }
                SEPPIA_TEST_EQ(models::measure_vision_request(batch, &encoder),
                               trace.peak - warm - cached);
            }
        }
    }
    Encoder encoder{};
    SEPPIA_TEST_EQ(models::measure_vision_request({}, &encoder), 0u);
    SEPPIA_TEST_EQ(models::measure_vision_request<Encoder>(batch, nullptr), 0u);
}

constexpr std::size_t aligned(std::size_t n) { return (n + 255) & ~std::size_t{255}; }

void test_grids() {
    for (int h = 1; h <= 384; ++h) {
        for (int w = 1; w <= 384; ++w) {
            for (int tile : {32, 40}) {
                const auto grid = vh::tile_grid(h, w, tile, tile == 40);
                const int tiles = ((h + tile - 1) / tile) * ((w + tile - 1) / tile);
                const auto valid = tiles * 4 + (tile == 40);
                SEPPIA_TEST_EQ(grid.tiles, tiles);
                SEPPIA_TEST_EQ(grid.sequence_padded, (valid + 63) & ~63);
                SEPPIA_TEST_EQ(grid.tiles_padded, (tiles + 15) & ~15);
                const int hidden = tile == 32 ? 2048 : 2304;
                SEPPIA_TEST_EQ(vh::embedding_bytes(grid.tiles_padded, hidden),
                               static_cast<std::size_t>(((tiles + 15) / 16) * 16 * hidden * 2));
            }
            const auto grid = vh::encode_grid(nc::vision_grid_spec(), h, w, 2, 14);
            const int rows = (h + 27) / 28;
            const int cols = (w + 27) / 28;
            SEPPIA_TEST_EQ(grid.n_patches, 4 * rows * cols);
            SEPPIA_TEST_EQ(grid.merged_tokens, rows * cols);
            SEPPIA_TEST_EQ(grid.total_tokens, rows * (cols + 1));
            SEPPIA_TEST_EQ(vh::embedding_bytes(grid.merged_tokens, 4096),
                           static_cast<std::size_t>(rows * cols * 8192));
        }
    }
}

void test_deepseek_trace() {
    for (int h = 1; h <= 171; ++h) {
        for (int w = 1; w <= 171; ++w) {
            for (std::size_t stage : {0u, 1u, 255u, 256u, 257u, 8192u}) {
                const auto p = ds::plan_vision_image(ds::VisionConfig{}, 2304, stage, h, w);
                const auto patches = static_cast<std::size_t>(((h + 13) / 14) * ((w + 13) / 14));
                const auto rows = static_cast<std::size_t>((h + 41) / 42);
                const auto cols = static_cast<std::size_t>((w + 41) / 42);
                const auto n = rows * cols;
                std::size_t offset = 0;
                const auto expect = [&](std::size_t actual, std::size_t size) {
                    SEPPIA_TEST_EQ(actual, offset);
                    offset += aligned(size);
                };
                expect(p.rgb, h * w * 3);
                if (stage) expect(p.stage, stage);
                expect(p.blas, 8u << 20);
                expect(p.patches, patches * 14 * 14 * 3 * 2);
                expect(p.hpos, patches * 4);
                expect(p.wpos, patches * 4);
                expect(p.x, patches * 2048);
                expect(p.xn, patches * 2048);
                expect(p.qkv, patches * 2048 * 3);
                expect(p.attention, patches * 2048);
                expect(p.gate_up, patches * 2816 * 4);
                expect(p.activation, patches * 2816 * 2);
                expect(p.merged, n * 9 * 2048);
                expect(p.fc1, n * 2304 * 2);
                expect(p.fc2, n * 2304 * 2);
                SEPPIA_TEST_EQ(p.memory.temporary_bytes, offset);
                SEPPIA_TEST_EQ(p.memory.output_bytes, (rows * (cols + 1) + 2) * 2304 * 2);
            }
        }
    }
}

void assert_layout(const vh::TowerLayout& layout, std::size_t prologue, std::size_t layer,
                   std::size_t layers, std::size_t epilogue) {
    const auto grant = layout.footprint();
    SEPPIA_TEST_EQ(layout.prologue_bytes, prologue);
    SEPPIA_TEST_EQ(layout.layer_stride_bytes, layer);
    SEPPIA_TEST_EQ(layout.epilogue_bytes, epilogue);
    SEPPIA_TEST_EQ(grant.resident_bytes, prologue + layer * layers + epilogue);
    SEPPIA_TEST_EQ(grant.stage_bytes, std::max({2 * prologue, 2 * layer, epilogue}));
    vh::verify_layout(grant, grant);
    auto stale = grant;
    ++stale.resident_bytes;
    SEPPIA_TEST_THROWS(vh::verify_layout(grant, stale), std::runtime_error);
    stale = grant;
    --stale.stage_bytes;
    SEPPIA_TEST_THROWS(vh::verify_layout(grant, stale), std::runtime_error);
}

void test_variable_towers() {
    for (int d : {32, 64, 128, 256, 512}) {
        for (int inter : {31, 32, 65, 256, 4096}) {
            for (int hidden : {17, 64, 127, 512, 2048}) {
                for (int layers : {1, 2, 17, 27, 128}) {
                    ds::VisionConfig deep{};
                    deep.num_layers = layers;
                    deep.hidden_size = d;
                    deep.head_dim = d / deep.num_heads;
                    deep.intermediate_size = inter;
                    const auto norm = aligned(4 * d);
                    const auto patch = aligned(14 * 14 * 3 * d * 2);
                    const auto self = aligned(2 * d * d);
                    const auto mlp = aligned(2 * d * inter);
                    const auto final = aligned(2 * hidden * hidden);
                    const auto direct = ds::plan_vision_weights(deep, hidden);
                    assert_layout(direct, patch, 2 * norm + aligned(6 * d * d) + self +
                                      aligned(4 * d * inter) + mlp, layers,
                                  norm + aligned(18 * hidden * d) + final + 3 * aligned(2 * hidden));
                    nc::VisionConfig nemo{};
                    nemo.num_layers = layers;
                    nemo.hidden = d;
                    nemo.heads = 4;
                    nemo.head_dim = d / 4;
                    nemo.ffn_hidden = inter;
                    for (int merge : {1, 2, 3, 5}) {
                        nemo.spatial_merge = merge;
                        const auto layout = nc::plan_vision_weights(nemo, hidden);
                        assert_layout(layout, patch + norm, 2 * norm + 4 * self + 3 * mlp, layers,
                                      norm + aligned(2 * d * d * merge * merge) +
                                          aligned(2 * hidden * d) + final);
                    }
                }
            }
        }
    }
}

void test_mixed_muse_layers() {
    test::TempDir tmp("vision_request");
    const auto path = tmp.child("mmproj.gguf");
    test::GgufWriter writer;
    writer.header(0, 0);
    uint64_t seed = 41;
    for (int layer = 0; layer < 2; ++layer) {
        const auto prefix = "v.blk." + std::to_string(layer) + ".";
        for (auto key : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
            const auto name = prefix + key + ".weight";
            if (layer == 0) writer.add_det_q8_0_tensor(name, {32, 32}, seed, 0.02f);
            else writer.add_det_bf16_tensor(name, {32, 32}, seed, 0.02f);
        }
    }
    writer.add_det_bf16_tensor("mm.0.weight", {128, 32}, seed, 0.02f);
    writer.add_det_bf16_tensor("mm.1.weight", {32, 32}, seed, 0.02f);
    writer.add_det_bf16_tensor("mm.2.weight", {32, 64}, seed, 0.02f);
    writer.emit_tensors();
    writer.write_to(path);
    const weights::checkpoint::Bundle bundle(path);
    mg::VisionConfig cfg{};
    cfg.hidden = 32;
    cfg.heads = 1;
    cfg.head_dim = 32;
    cfg.num_layers = 2;
    cfg.inter_size = cfg.adapter_dim = 32;
    cfg.pos_emb_size = 8;
    cfg.patch_size = 4;
    const auto packed = mg::plan_vision_weights(bundle, cfg, 64);
    const std::size_t pro = 32 * 4 * 4 * 3 * 2 + 8 * 8 * 32 * 2 + 2 * 256;
    const std::size_t epi = 2 * 256 + (128 * 32 + 32 * 32 + 32 * 64) * 2;
    const std::size_t bf16 = 4 * 256 + 6 * 2048;
    const std::size_t q8 = 4 * 256 + 6 * 1024 + 4 * 256;
    assert_layout(packed.layout, pro, bf16, 2, epi);
    SEPPIA_TEST_EQ(packed.layout.layers.at(0).layer_bytes, q8);
    SEPPIA_TEST_EQ(packed.layout.layers.at(1).layer_off, pro + bf16);
}

void test_invalid_requests() {
    SEPPIA_TEST_EQ(vh::sum(0, k_max_bytes), k_max_bytes);
    SEPPIA_TEST_EQ(vh::product(k_max_bytes, 0), 0u);
    SEPPIA_TEST_EQ(vh::product(k_max_bytes, 1), k_max_bytes);
    SEPPIA_TEST_THROWS((void)vh::sum(k_max_bytes, 1), std::overflow_error);
    SEPPIA_TEST_THROWS((void)vh::product(k_max_bytes, 2), std::overflow_error);
    SEPPIA_TEST_THROWS((void)vh::plan_stage(k_max_bytes / 2 + 1, 0, 0), std::overflow_error);
    SEPPIA_TEST_THROWS((void)vh::plan_stage(0, k_max_bytes, 0), std::overflow_error);
    SEPPIA_TEST_EQ(vh::plan_stage(0, 0, k_max_bytes).total_bytes, k_max_bytes);
    for (int bad : {-1, 0, k_max_dim}) {
        SEPPIA_TEST_THROWS((void)vh::tile_grid(bad, 3, 40, true), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)vh::tile_grid(3, bad, 32, false), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)vh::encode_grid({}, bad, 14, 2, 14), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)ds::plan_vision_image({}, 64, 0, bad, 2), std::invalid_argument);
        ds::VisionConfig deep{};
        deep.merge_size = bad;
        SEPPIA_TEST_THROWS((void)ds::plan_vision_weights(deep, 64), std::invalid_argument);
        nc::VisionConfig nemo{};
        nemo.patch_size = bad;
        SEPPIA_TEST_THROWS((void)nc::plan_vision_weights(nemo, 64), std::invalid_argument);
    }
    struct Broken {
        vh::ImageMemory measure_image(int, int w) {
            if (w == 0) throw std::invalid_argument("missing shape");
            return {k_max_bytes - 1, 1};
        }
    } broken;
    std::array<PromptImage, 2> images{{{k_max_dim - 1, 128, 128, {}}, {0, 1, 1, {}}}};
    const auto active = models::filter_active_prompt_images(images, {}, k_max_dim - 2, k_max_dim);
    SEPPIA_TEST_EQ(active.size(), 1u);
    SEPPIA_TEST_EQ(models::measure_vision_request(active, &broken), k_max_bytes);
    SEPPIA_TEST_THROWS((void)models::measure_vision_request(images, &broken), std::overflow_error);
    images[1].width_px = 0;
    SEPPIA_TEST_THROWS((void)models::measure_vision_request(images, &broken), std::invalid_argument);
}

struct TestBuffer {
    inline static int fail_at = 0;
    inline static int acquisitions = 0;
    inline static Trace trace{};
    std::size_t size = 0;

    static void attempt() {
        if (++acquisitions == fail_at) throw std::bad_alloc();
    }

    explicit TestBuffer(std::size_t bytes) : size(bytes) {
        if (bytes > 0) attempt();
        trace.allocate(size);
    }
    TestBuffer(TestBuffer&& other) noexcept : size(std::exchange(other.size, 0)) {}
    TestBuffer& operator=(TestBuffer&& other) noexcept {
        reset();
        size = std::exchange(other.size, 0);
        return *this;
    }
    ~TestBuffer() { reset(); }
    void reset() { trace.live -= std::exchange(size, 0); }
    std::size_t bytes() const noexcept { return size; }
};

void test_workspace_unwind() {
    for (const std::size_t old_stage : {0u, 32u, 64u, 128u}) {
        for (const std::size_t old_scratch : {0u, 63u, 64u, 65u}) {
            const int steps = 2 + (old_stage < 64) + (old_scratch < 64);
            for (int fail = 1; fail <= steps; ++fail) {
                SEPPIA_TEST_EQ(TestBuffer::trace.live, 0u);
                TestBuffer::trace = {};
                TestBuffer stage_cache(old_stage);
                TestBuffer scratch_cache(old_scratch);
                const auto run = [&] {
                    auto stage = vh::take_workspace(stage_cache, vh::growth(64, stage_cache.bytes()));
                    auto scratch = vh::take_workspace(scratch_cache, vh::growth(64, scratch_cache.bytes()));
                    TestBuffer output(17);
                    TestBuffer::attempt();
                    stage_cache = std::move(stage);
                    scratch_cache = std::move(scratch);
                };
                TestBuffer::acquisitions = 0;
                TestBuffer::fail_at = fail;
                SEPPIA_TEST_THROWS(run(), std::bad_alloc);
                SEPPIA_TEST_EQ(TestBuffer::trace.live, stage_cache.bytes() + scratch_cache.bytes());
                SEPPIA_TEST_CHECK(stage_cache.bytes() <= old_stage);
                SEPPIA_TEST_CHECK(scratch_cache.bytes() <= old_scratch);
                TestBuffer::fail_at = 0;
                const auto needed = vh::growth(64, stage_cache.bytes()) +
                                    vh::growth(64, scratch_cache.bytes()) + 17;
                const auto expected = TestBuffer::trace.live + needed;
                TestBuffer::trace.peak = 0;
                run();
                SEPPIA_TEST_EQ(TestBuffer::trace.peak, expected);
                SEPPIA_TEST_EQ(TestBuffer::trace.live, expected - 17);
                run();
                SEPPIA_TEST_EQ(TestBuffer::trace.peak, expected);
                SEPPIA_TEST_EQ(TestBuffer::trace.live, expected - 17);
            }
        }
    }
    SEPPIA_TEST_EQ(TestBuffer::trace.live, 0u);
}

void test_explicit_floor() {
    using models::ReclaimAction;
    using models::ReclaimMode;
    using models::ReclaimState;
    using models::next_reclaim_step;
    for (std::size_t floor = 0; floor <= 64; ++floor) {
        for (std::size_t need = 1; need <= 128; ++need) {
            for (std::size_t available = 0; available <= 193; ++available) {
                const auto step = next_reclaim_step(ReclaimState{
                    .free_vram_bytes = available,
                    .need_bytes = need,
                    .can_lend_moe = true,
                    .prev_lent_bytes = 4096,
                    .mode = ReclaimMode::strict_floor,
                    .floor_bytes = floor,
                });
                if (available < need + floor) {
                    SEPPIA_TEST_EQ(step.action, ReclaimAction::lend_moe);
                    SEPPIA_TEST_EQ(step.deficit_bytes, need + floor - available);
                    SEPPIA_TEST_EQ(step.target_lent_bytes, 4096 + need + floor - available);
                } else {
                    SEPPIA_TEST_EQ(step.action, ReclaimAction::none);
                    SEPPIA_TEST_EQ(step.deficit_bytes, 0u);
                }
            }
            SEPPIA_TEST_THROWS(
                (void)next_reclaim_step(ReclaimState{.free_vram_bytes = need + floor - 1,
                                                     .need_bytes = need,
                                                     .mode = ReclaimMode::strict_floor,
                                                     .floor_bytes = floor}),
                std::runtime_error);
            SEPPIA_TEST_EQ(next_reclaim_step(ReclaimState{.free_vram_bytes = need + floor,
                                                          .need_bytes = need,
                                                          .mode = ReclaimMode::strict_floor,
                                                          .floor_bytes = floor})
                               .action,
                           ReclaimAction::none);
        }
    }
    const auto unknown = std::nullopt;
    SEPPIA_TEST_EQ(next_reclaim_step(ReclaimState{.free_vram_bytes = unknown,
                                                  .need_bytes = 42,
                                                  .reservoir_bytes = 4096,
                                                  .can_release_scratch = true,
                                                  .can_lend_moe = true})
                       .action,
                   ReclaimAction::none);
    SEPPIA_TEST_EQ(next_reclaim_step(ReclaimState{.free_vram_bytes = unknown,
                                                  .need_bytes = 0,
                                                  .reservoir_bytes = 4096,
                                                  .can_release_scratch = true,
                                                  .can_lend_moe = true,
                                                  .mode = ReclaimMode::strict_floor,
                                                  .floor_bytes = 8192})
                       .action,
                   ReclaimAction::none);
    SEPPIA_TEST_THROWS((void)next_reclaim_step(ReclaimState{.free_vram_bytes = unknown,
                                                            .need_bytes = 1,
                                                            .can_lend_moe = true,
                                                            .mode = ReclaimMode::strict_floor,
                                                            .floor_bytes = 0}),
                       std::runtime_error);
    SEPPIA_TEST_THROWS((void)next_reclaim_step(ReclaimState{.free_vram_bytes = unknown,
                                                            .need_bytes = 1,
                                                            .reservoir_bytes = 4096,
                                                            .can_release_scratch = true,
                                                            .can_lend_moe = true,
                                                            .mode = ReclaimMode::strict_floor,
                                                            .floor_bytes = 8192}),
                       std::runtime_error);
    const models::ReclaimStep sat_lend = next_reclaim_step(ReclaimState{.free_vram_bytes = 0,
                                                                        .need_bytes = 1,
                                                                        .can_lend_moe = true,
                                                                        .prev_lent_bytes = k_max_bytes});
    SEPPIA_TEST_EQ(sat_lend.action, ReclaimAction::lend_moe);
    SEPPIA_TEST_EQ(sat_lend.deficit_bytes, std::size_t{1});
    SEPPIA_TEST_EQ(sat_lend.target_lent_bytes, k_max_bytes);

    const models::ReclaimStep sat_floor =
        next_reclaim_step(ReclaimState{.free_vram_bytes = 0,
                                       .need_bytes = 1,
                                       .can_lend_moe = true,
                                       .mode = ReclaimMode::strict_floor,
                                       .floor_bytes = k_max_bytes});
    SEPPIA_TEST_EQ(sat_floor.action, ReclaimAction::lend_moe);
    SEPPIA_TEST_EQ(sat_floor.deficit_bytes, k_max_bytes);
    SEPPIA_TEST_EQ(sat_floor.target_lent_bytes, k_max_bytes);
}

void test_vision_request() {
    test_workspace_unwind();
    test_explicit_floor();
    test_request_order();
    test_grids();
    test_deepseek_trace();
    test_variable_towers();
    test_mixed_muse_layers();
    test_invalid_requests();
}

}  // namespace

int main() {
    return seppia::test::run("models_vision_request", test_vision_request);
}
