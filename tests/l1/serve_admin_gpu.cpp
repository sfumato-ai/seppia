#include "core/os.h"
#include "l1_common.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve/telemetry.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void test_gpu_telemetry_live_sample() {
    if (test::skip_without_gpu()) SEPPIA_TEST_SKIP("no CUDA GPU");
    const auto snap = seppia::serve::telemetry::sample();
    SEPPIA_TEST_CHECK(snap.system.ram_total_bytes > 0);
    if (snap.gpu.util_pct.has_value()) {
        SEPPIA_TEST_CHECK(*snap.gpu.util_pct >= 0 && *snap.gpu.util_pct <= 100);
    }
    if (snap.gpu.temp_c.has_value()) {
        SEPPIA_TEST_CHECK(*snap.gpu.temp_c > 0 && *snap.gpu.temp_c < 130);
    }
}

void test_gpu_admin_limits_max_batch_clamped_persistence() {
    const auto model_path = test::l1::skip_unless_gpu_and_model();
    if (!model_path.has_value()) SEPPIA_TEST_SKIP("SEPPIA_MODEL_PATH not set or no CUDA GPU");

    test::VramScope vram;
    serve::ModelSpec spec_a;
    spec_a.id = "gpu-admin-a";
    spec_a.engine_options = test::l1::make_base_options(*model_path, 2048, false, false);
    spec_a.engine_options.max_batch_slots = 2;
    spec_a.device_indices = {0};

    serve::ModelSpec spec_b = spec_a;
    spec_b.id = "gpu-admin-b";

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.queue_timeout_s = 60.0;

    serve::ModelRouter router({spec_a, spec_b}, ropts, [](const serve::ModelSpec& spec) {
        auto eng = open_engine(spec.engine_options);
        auto fmt = models::load_chat_format(spec.engine_options.model_path);
        return serve::LoadedModel{std::move(eng), std::move(fmt)};
    });
    SEPPIA_TEST_CHECK(router.load("gpu-admin-a").ok());

    serve::ServerOptions opts;
    opts.admin_api_key = "gpu-adm-key";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;

    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client adm("127.0.0.1", server.admin_port());
    adm.set_read_timeout(30, 0);
    const httplib::Headers hdr{{"X-Admin-Key", "gpu-adm-key"}};

    const auto r1 = adm.Patch("/admin/limits", hdr, R"({"max_batch":1})", "application/json");
    SEPPIA_TEST_CHECK(r1 != nullptr && r1->status == 200);
    SEPPIA_TEST_EQ(Json::parse(r1->body).at("max_batch").get<int>(), 1);
    SEPPIA_TEST_EQ(router.effective_max_batch(), 1);
    {
        const auto st1 = adm.Get("/v1/stats", hdr);
        SEPPIA_TEST_CHECK(st1 != nullptr && st1->status == 200);
        SEPPIA_TEST_EQ(Json::parse(st1->body).at("batch").at("max").get<int>(), 1);
    }

    const auto r2 = adm.Patch("/admin/limits", hdr, R"({"max_batch":2})", "application/json");
    SEPPIA_TEST_CHECK(r2 != nullptr && r2->status == 200);
    SEPPIA_TEST_EQ(Json::parse(r2->body).at("max_batch").get<int>(), 2);
    SEPPIA_TEST_EQ(router.effective_max_batch(), 2);

    SEPPIA_TEST_CHECK(router.load("gpu-admin-b").ok());
    SEPPIA_TEST_CHECK(router.is_ready("gpu-admin-b"));
    SEPPIA_TEST_EQ(router.effective_max_batch(), 2);

    const auto r3 = adm.Patch("/admin/limits", hdr, R"({"max_batch":1})", "application/json");
    SEPPIA_TEST_CHECK(r3 != nullptr && r3->status == 200);
    SEPPIA_TEST_EQ(Json::parse(r3->body).at("max_batch").get<int>(), 1);
    SEPPIA_TEST_EQ(router.effective_max_batch(), 1);

    SEPPIA_TEST_CHECK(router.load("gpu-admin-a").ok());
    SEPPIA_TEST_CHECK(router.is_ready("gpu-admin-a"));
    SEPPIA_TEST_EQ(router.effective_max_batch(), 1);
    {
        const auto st2 = adm.Get("/v1/stats", hdr);
        SEPPIA_TEST_CHECK(st2 != nullptr && st2->status == 200);
        const Json stats = Json::parse(st2->body);
        SEPPIA_TEST_EQ(stats.at("batch").at("max").get<int>(), 1);
        const Json& mmap = stats.at("memory_map");
        SEPPIA_TEST_CHECK(mmap.at("tiers").is_array() && mmap.at("tiers").size() >= 2u);
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("tier").get<std::string>(), std::string("vram"));
        SEPPIA_TEST_EQ(mmap.at("tiers")[1].at("tier").get<std::string>(),
                       std::string("pinned_ram"));
        SEPPIA_TEST_CHECK(mmap.at("segments").is_array() && !mmap.at("segments").empty());
        SEPPIA_TEST_CHECK(mmap.at("layers").is_array());
    }

    SEPPIA_TEST_CHECK(router.unload("gpu-admin-a").ok());
    server.stop();
    router.close();
    vram.check_clean("serve_admin_gpu");
}

}  // namespace

int main() {
    return seppia::test::run("serve_admin_gpu", [] {
        test_gpu_telemetry_live_sample();
        test_gpu_admin_limits_max_batch_clamped_persistence();
    });
}
