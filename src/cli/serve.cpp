#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "cli/hud.h"
#include "cli/sfumato_ui.h"
#include "core/host/log.h"
#include "core/host/os.h"
#include "core/host/parse.h"
#include "image/image.h"
#include "seppia/engine.h"
#include "serve/http.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <algorithm>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::cli {
namespace {

#ifdef _WIN32
HANDLE g_stop_event = nullptr;

void on_signal(int) noexcept {
    if (g_stop_event != nullptr) SetEvent(g_stop_event);
}
#else
int g_stop_pipe[2] = {-1, -1};

void on_signal(int) noexcept {
    const char c = 's';
    if (g_stop_pipe[1] >= 0) (void)!::write(g_stop_pipe[1], &c, 1);
}
#endif

constexpr auto k_log_levels = std::to_array<std::pair<std::string_view, log::Level>>({
    {"trace", log::Level::trace},
    {"debug", log::Level::debug},
    {"info", log::Level::info},
    {"warn", log::Level::warn},
    {"warning", log::Level::warn},
    {"error", log::Level::error},
    {"off", log::Level::off},
});

Sampling generation_defaults(const std::filesystem::path& model_path) {
    Sampling s;
    if (!std::filesystem::is_directory(model_path)) return s;
    std::ifstream in(model_path / "generation_config.json");
    if (!in) return s;
    try {
        const auto cfg = nlohmann::json::parse(in);
        auto read_f = [&](const char* key, float lo, float hi, float& dst, bool open_lo = false) {
            const auto it = cfg.find(key);
            if (it == cfg.end() || !it->is_number()) return;
            const float v = it->get<float>();
            if ((open_lo ? v > lo : v >= lo) && v <= hi) dst = v;
        };
        read_f("temperature", 0.0f, 2.0f, s.temperature);
        read_f("top_p", 0.0f, 1.0f, s.top_p, true);
        if (const auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) {
            const int k = it->get<int>();
            if (k > 0) s.top_k = k;
        }
        read_f("min_p", 0.0f, 1.0f, s.min_p);
        read_f("presence_penalty", -2.0f, 2.0f, s.presence_penalty);
        read_f("frequency_penalty", -2.0f, 2.0f, s.frequency_penalty);
        read_f("repetition_penalty", 0.0f, 1e9f, s.repeat_penalty, true);
        read_f("repeat_penalty", 0.0f, 1e9f, s.repeat_penalty, true);
    } catch (const nlohmann::json::exception&) {
    }
    return s;
}

bool is_loopback_host(std::string_view host) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(host));
    if (lower == "localhost" || lower == "::1" || lower == "[::1]") return true;
    if (!lower.starts_with("127.")) return false;
    return std::all_of(lower.begin(), lower.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || c == '.';
    });
}

}  // namespace

int serve(int argc, char** argv) {
    EngineFlags ef;
    std::string host = "127.0.0.1";
    std::string model_id;
    std::string log_level = "INFO";
    std::string structured_outputs_opt = "on";
    std::string api_key;
    std::string api_key_file;
    std::string cors_origin = "*";
    int port = 8003;
    int max_queue = 4;
    int max_model_len = 0;
    int image_max_tokens = 4096;
    int max_images = 16;
    int max_image_tokens = 32768;
    double temperature = -1.0;
    double top_p = -1.0;
    int top_k = -1;
    double min_p = 0.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repeat_penalty = 1.0;
    int repeat_last_n = 0;
    bool no_banner = false;
    bool hud = false;

    ArgParser ap("seppia serve", "OpenAI-compatible HTTP/SSE server and offline seppia chat UI.");
    add_engine_flags(ap, ef);
    ap.section("serve options");
    ap.option("--host", "ADDR", "address to bind (default: 127.0.0.1)", &host);
    ap.option("--port", "PORT", "port to listen on (default: 8003)", &port);
    ap.option("--api-key", "KEY", "require this key on every /v1/* route (default: no auth)", &api_key);
    ap.option("--api-key-file", "PATH", "read the key from a file, keeping it out of the process list",
              &api_key_file);
    ap.advanced_option("--max-queue", "N", "waiting requests allowed behind active job (default: 4)", &max_queue);
    ap.advanced_option("--max-model-len", "N", "override API context limit", &max_model_len);
    ap.option("--model-id", "NAME", "model name reported by API", &model_id);
    ap.option("--log-level", "LEVEL", "TRACE, DEBUG, INFO, WARN, ERROR, OFF (default: INFO)", &log_level);
    ap.advanced_flag("--no-banner", "suppress startup banner", &no_banner);
    ap.flag("--hud", "live console panel instead of per-request log lines", &hud);
    ap.option("--cors-origin", "ORIGIN", "CORS Access-Control-Allow-Origin (default: *, 'off' to disable)",
              &cors_origin);
    ap.option("--temperature", "F", "default sampling temperature [0, 2]", &temperature);
    ap.option("--top-p", "F", "default nucleus sampling top_p (0, 1]", &top_p);
    ap.option("--top-k", "N", "default top_k (0 = off)", &top_k);
    ap.option("--min-p", "F", "default min_p [0, 1] (0 = off)", &min_p);
    ap.option("--presence-penalty", "F", "default presence_penalty [-2, 2]", &presence_penalty);
    ap.option("--frequency-penalty", "F", "default frequency_penalty [-2, 2]", &frequency_penalty);
    ap.option("--repeat-penalty", "F", "default repeat_penalty (> 0, 1 = off)", &repeat_penalty);
    ap.option("--repeat-last-n", "N", "default repeat_last_n (-1 = prompt+gen, 0 = all gen, >0 = window)",
              &repeat_last_n);
    ap.toggle("--structured-outputs", "on|off",
              "enforce response_format JSON schemas via XGrammar (default: on)",
              &structured_outputs_opt, "on", [](std::string_view v) {
                  const std::string lo = parse::ascii_lower(v);
                  return lo == "on" || lo == "off";
              });
    ap.alias("--no-structured-outputs", "--structured-outputs", "off");
    ap.advanced_option("--image-max-tokens", "N", "max tokens (40x40 tiles) per single image (default: 4096)", &image_max_tokens);
    ap.advanced_option("--max-images", "N", "max images per request; extras omitted with a note (default: 16)", &max_images);
    ap.advanced_option("--max-image-tokens", "N", "max total image tokens across all images in a request (default: 32768)", &max_image_tokens);
    ap.parse(argc, argv);

    if (image_max_tokens < 1 || image_max_tokens > image::k_max_tokens || max_images < 0 || max_image_tokens < 0) {
        std::cerr << "seppia serve: error: invalid image limits\n";
        return 2;
    }
    if (ap.given("--temperature") && (temperature < 0.0 || temperature > 2.0)) {
        std::cerr << "seppia serve: error: --temperature must be in [0, 2]\n";
        return 2;
    }
    if (ap.given("--top-p") && (top_p <= 0.0 || top_p > 1.0)) {
        std::cerr << "seppia serve: error: --top-p must be in (0, 1]\n";
        return 2;
    }
    if (ap.given("--top-k") && top_k < 0) {
        std::cerr << "seppia serve: error: --top-k must be >= 0 (0 = off)\n";
        return 2;
    }
    if (ap.given("--min-p") && !(min_p >= 0.0 && min_p <= 1.0)) {
        std::cerr << "seppia serve: error: --min-p must be in [0, 1]\n";
        return 2;
    }
    if (ap.given("--presence-penalty") && !(presence_penalty >= -2.0 && presence_penalty <= 2.0)) {
        std::cerr << "seppia serve: error: --presence-penalty must be in [-2, 2]\n";
        return 2;
    }
    if (ap.given("--frequency-penalty") && !(frequency_penalty >= -2.0 && frequency_penalty <= 2.0)) {
        std::cerr << "seppia serve: error: --frequency-penalty must be in [-2, 2]\n";
        return 2;
    }
    if (ap.given("--repeat-penalty") && !(repeat_penalty > 0.0)) {
        std::cerr << "seppia serve: error: --repeat-penalty must be > 0\n";
        return 2;
    }
    if (ap.given("--repeat-last-n") && repeat_last_n < -1) {
        std::cerr << "seppia serve: error: --repeat-last-n must be >= -1\n";
        return 2;
    }
    if (max_queue < 0 || port < 0 || port > 65535) {
        std::cerr << "seppia serve: error: invalid --port or --max-queue\n";
        return 2;
    }
    const std::string so_lower = parse::ascii_lower(parse::trim_ascii(structured_outputs_opt));
    if (so_lower != "on" && so_lower != "off") {
        std::cerr << "seppia serve: error: --structured-outputs must be on or off\n";
        return 2;
    }

    try {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(log_level));
        log::init(parse::named("--log-level", log_level, k_log_levels, lower));
    } catch (const std::invalid_argument&) {
        std::cerr << "seppia serve: error: unknown --log-level '" << log_level << "'\n";
        return 2;
    }
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif

    const bool key_inline = ap.given("--api-key");
    const bool key_from_file = ap.given("--api-key-file");
    if (key_inline && key_from_file) {
        std::cerr << "seppia serve: error: pass --api-key or --api-key-file, not both\n";
        return 2;
    }
    if (key_from_file) {
        try {
            api_key = os::read_text(api_key_file);
        } catch (const std::exception& e) {
            std::cerr << "seppia serve: error: cannot read --api-key-file: " << e.what() << "\n";
            return 2;
        }
    }
    if (!key_inline && !key_from_file) api_key = env::str("SEPPIA_API_KEY");
    api_key = std::string{parse::trim_ascii(api_key)};
    if ((key_inline || key_from_file) && api_key.empty()) {
        std::cerr << "seppia serve: error: the API key is empty\n";
        return 2;
    }
    if (api_key.find_first_of("\r\n") != std::string::npos) {
        std::cerr << "seppia serve: error: the API key must not contain a newline\n";
        return 2;
    }

    try {
        const Options options = build_engine_options(ap, ef);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia serve: error: MODEL path is required\n";
            return 2;
        }

        const auto t_start = std::chrono::steady_clock::now();
        const text::ChatFormat fmt = models::load_chat_format(options.model_path);
        std::unique_ptr<Engine> engine;
        {
            const std::string load_label =
                !model_id.empty() ? model_id : options.model_path.stem().string();
            LoadProgressHud loader(!no_banner && os::is_tty_stdout(), load_label);
            engine = open_engine(options);
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = max_queue;
        srv_opts.structured_outputs = (so_lower == "on");
        srv_opts.api_key = api_key;
        const std::string cors_trimmed(parse::trim_ascii(cors_origin));
        srv_opts.cors_origin =
            parse::ascii_lower(cors_trimmed) == "off" ? std::string{} : cors_trimmed;
        srv_opts.max_model_len = max_model_len;
        srv_opts.model_id = model_id;
        srv_opts.sampling = generation_defaults(options.model_path);
        if (ap.given("--temperature")) srv_opts.sampling.temperature = static_cast<float>(temperature);
        if (ap.given("--top-p")) srv_opts.sampling.top_p = static_cast<float>(top_p);
        if (ap.given("--top-k")) {
            srv_opts.sampling.top_k = top_k > 0 ? std::optional<int>(top_k) : std::nullopt;
        }
        if (ap.given("--min-p")) srv_opts.sampling.min_p = static_cast<float>(min_p);
        if (ap.given("--presence-penalty")) {
            srv_opts.sampling.presence_penalty = static_cast<float>(presence_penalty);
        }
        if (ap.given("--frequency-penalty")) {
            srv_opts.sampling.frequency_penalty = static_cast<float>(frequency_penalty);
        }
        if (ap.given("--repeat-penalty")) {
            srv_opts.sampling.repeat_penalty = static_cast<float>(repeat_penalty);
        }
        if (ap.given("--repeat-last-n")) srv_opts.sampling.repeat_last_n = repeat_last_n;
        srv_opts.images.enabled = engine->has_vision();
        srv_opts.images.limits.max_tokens = image_max_tokens;
        srv_opts.images.limits.tile_px = engine->vision_tile_px();
        srv_opts.images.max_images = max_images;
        srv_opts.images.max_total_tokens = max_image_tokens;

        serve::Server server(*engine, fmt, srv_opts);
        if (!server.bind(host, port)) {
            log::error("cannot bind " + host + ":" + std::to_string(port));
            return 1;
        }
#ifdef _WIN32
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (g_stop_event == nullptr) throw std::runtime_error("CreateEventW() failed");
#else
        if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        LiveStats stats = engine->live_stats();
        if (!server.model_id().empty()) stats.model_id = server.model_id();
        if (stats.ready_s <= 0.0) {
            stats.ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + host + ":" + std::to_string(server.port());
        const bool use_hud = hud && os::is_tty_stdout();
        if (!no_banner && !use_hud) print_banner(stats, url, has_colour());

        Hud panel;
        if (hud && !os::is_tty_stdout()) {
            log::warn("--hud needs a terminal; falling back to per-request log lines");
        } else if (hud) {
            Engine* engine_ptr = engine.get();
            const std::string key_mode = api_key.empty() ? "none" : "required";
            const bool schema_on = (so_lower == "on");
            panel.start(
                [engine_ptr, url, key_mode, schema_on, model_id](HudState& st) {
                    st.stats = engine_ptr->live_stats();
                    if (!model_id.empty()) st.stats.model_id = model_id;
                    st.tel = serve::telemetry::sample();
                    st.url = url;
                    st.key_mode = key_mode;
                    st.structured_outputs = schema_on;
                },
                8);
        }

        if (api_key.empty() && !is_loopback_host(host)) {
            log::warn("listening on " + host +
                      " with no --api-key: anyone able to reach this port can submit prompts "
                      "and spend this GPU");
        } else if (!api_key.empty()) {
            log::info("API key required on /v1/* routes");
        }

        bool listened = true;
        std::thread listener([&] {
            listened = server.listen();
            on_signal(0);
        });

#ifdef _WIN32
        (void)WaitForSingleObject(g_stop_event, INFINITE);
        server.stop();
        listener.join();
        CloseHandle(g_stop_event);
        g_stop_event = nullptr;
#else
        char ch = 0;
        while (::read(g_stop_pipe[0], &ch, 1) < 0 && errno == EINTR) {
        }
        server.stop();
        listener.join();
        ::close(g_stop_pipe[0]);
        ::close(g_stop_pipe[1]);
        g_stop_pipe[0] = g_stop_pipe[1] = -1;
#endif

        panel.stop();

        if (!listened) {
            log::error("listen failed on " + host + ":" + std::to_string(server.port()));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        log::error(e.what());
        return 1;
    }
}

}
