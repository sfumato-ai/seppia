#include "l1_common.h"

#include "image/image.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

std::filesystem::path find_fixtures_dir() { return seppia::test::golden_path("vision/fixtures"); }

image::Image load_fixture_image(const std::filesystem::path& path, const image::GridSpec& grid) {
    std::ifstream in(path, std::ios::binary);
    SEPPIA_TEST_CHECK(in.good());
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    image::Limits lim{};
    lim.grid = grid;
    lim.tile_px = grid.tile_px > 0 ? grid.tile_px : image::k_tile_px;
    return image::decode(bytes, lim);
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    Options opt = make_base_options(*model_path, 4096, true, true);
    auto engine = open_engine(opt);
    if (!engine->has_vision()) {
        std::printf("SKIP: loaded model has no vision encoder\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_vision", [&] {
        const std::filesystem::path red_path = find_fixtures_dir() / "solid_red_40x40.png";
        SEPPIA_TEST_CHECK(std::filesystem::exists(red_path));

        const int image_pos = 16;
        image::Image decoded = load_fixture_image(red_path, engine->vision_grid());
        const int img_tokens = decoded.tokens();
        PromptImage img{
            image_pos,
            decoded.height_px,
            decoded.width_px,
            std::make_shared<const std::vector<uint8_t>>(std::move(decoded.rgb)),
        };

        std::vector<int32_t> prompt = make_random_ids(601, image_pos);
        for (int k = 0; k < img_tokens; ++k) prompt.push_back(image::token_id(decoded.hash, k));
        const auto tail = make_random_ids(602, 16);
        prompt.insert(prompt.end(), tail.begin(), tail.end());

        const std::vector<PromptImage> images = {img};
        const Sampling greedy = greedy_sampling();
        const GenOut out1 = run_generate(*engine, prompt, 16, greedy, images);
        SEPPIA_TEST_EQ(out1.tokens.size(), std::size_t{16});

        const GenOut out2 = run_generate(*engine, prompt, 16, greedy, images);
        SEPPIA_TEST_CHECK(out1.tokens == out2.tokens);
        SEPPIA_TEST_CHECK(out2.stats.reuse != ReuseMode::none);

        std::printf("PASS model_vision: %dx%d fixture (%d image tokens, reuse=%s)\n",
                    img.width_px, img.height_px, img_tokens,
                    std::string(name_of(out2.stats.reuse)).c_str());
    });
}
