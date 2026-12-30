#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "cli/hud.h"
#include "cli/models_preset.h"
#include "cli/sampling_defaults.h"
#include "cli/sfumato_ui.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "cuda/probe.h"
#include "vision/image.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/i18n.h"
#include "serve/router.h"
#include "serve/telemetry.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

constexpr auto k_log_levels = std::to_array<std::pair<std::string_view, log::Level>>({
    {"trace", log::Level::trace},
    {"debug", log::Level::debug},
    {"info", log::Level::info},
    {"warn", log::Level::warn},
    {"warning", log::Level::warn},
    {"error", log::Level::error},
    {"off", log::Level::off},
});

}  // namespace

int cmd_serve(int argc, char** argv) {
    ServeFlags f;
    ArgParser ap("seppia serve", "OpenAI-compatible HTTP/SSE server and offline seppia chat UI.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    ServeEnvConfig env_cfg{};
    int thinking_loop_ngram_tokens = 0;
    try {
        env_cfg = resolve_serve_env(ap, f);
        check_flags(ap, f, vision::k_max_tokens);
        thinking_loop_ngram_tokens = parse_thinking_loop_guard(f.thinking_loop_guard_opt);
        if (!f.listen.empty()) std::tie(f.host, f.port) = parse_listen_addr(f.listen);
    } catch (const std::invalid_argument& e) {
        std::cerr << "seppia serve: error: " << e.what() << "\n";
        return 2;
    }
    const bool structured_outputs_enabled =
        parse_toggle_bool("--structured-outputs", f.structured_outputs_opt);
    bool show_banner = parse_toggle_bool("--banner", f.banner);
    if (!ap.given("--banner")) {
        if (const auto env_banner = env::flag("SEPPIA_BANNER"); env_banner.has_value()) {
            show_banner = *env_banner;
        }
    }

    try {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(f.log_level));
        log::init(parse::named("--log-level", f.log_level, k_log_levels, lower));
    } catch (const std::invalid_argument&) {
        std::cerr << "seppia serve: error: unknown --log-level '" << f.log_level << "'\n";
        return 2;
    }
    const std::string lf = parse::ascii_lower(parse::trim_ascii(f.log_format));
    log::set_format(lf == "json" ? log::Format::json : log::Format::text);
    log::set_zdr(f.zdr);

    const std::string& api_key = env_cfg.api_key;
    const std::string& admin_api_key = env_cfg.admin_api_key;
    if (f.admin_port > 0 && !serve::is_loopback_host(f.admin_host) && admin_api_key.empty() &&
        !f.unsafe_admin_no_auth) {
        std::cerr << "seppia serve: error: refusing to bind --admin-host " << f.admin_host
                  << " without --admin-api-key (pass --unsafe-admin-no-auth to override)\n";
        return 2;
    }
    const std::string& resolved_lang = env_cfg.resolved_lang;

    try {
        Options base_options = build_engine_options(ap, f.engine);
        if (f.zdr) apply_zdr(base_options);

        const bool use_preset = !f.models_preset.empty();
        std::optional<PresetPlan> preset_plan;
        if (use_preset) {
            preset_plan = resolve_preset(load_preset_file(os::path_from_utf8(f.models_preset)), ap);
            if (preset_plan->cache_isolation.has_value() && !ap.given("--cache-isolation") && !f.zdr) {
                base_options.cache_isolation = *preset_plan->cache_isolation;
            }
        }
        const bool lazy_start = use_preset && preset_plan->load_on_startup.empty();
        const bool multi_model_cli = use_preset || !f.models.empty() || !f.models_config.empty();
        if (!multi_model_cli && base_options.model_path.empty()) {
            std::cerr << ap.usage()
                      << "seppia serve: error: MODEL path or --model/--models-config/--models-preset is required\n";
            return 2;
        }

        const auto t_start = std::chrono::steady_clock::now();
        const ResolvedSampling resolved = resolve_sampling(ap, f, base_options);
        const sampling::Defaults& model_sampling = resolved.model;
        const Sampling& default_sampling = resolved.values;
        const bool cli_sampling = resolved.cli;

        std::vector<serve::ModelSpec> specs;
        if (use_preset) {
            specs = plan_preset_specs(*preset_plan, ap, strip_catalog_args(argc, argv), f.zdr);
            const auto startup = std::find_if(specs.begin(), specs.end(), [&](const serve::ModelSpec& m) {
                return m.id == preset_plan->load_on_startup;
            });
            if (startup != specs.end()) std::rotate(specs.begin(), startup, startup + 1);
        } else {
            if (!f.models_config.empty()) {
                specs = load_models_config_file(f.models_config, ap, f, base_options);
            }
            for (const std::string& raw : f.models) {
                specs.push_back(parse_model_cli_spec(raw, ap, f, base_options));
            }
        }

        if (f.engine.gpu_plan) {
            if (!multi_model_cli) return run_gpu_plan_dry_run(base_options, false);
            int worst_rc = 0;
            for (const serve::ModelSpec& spec : specs) {
                std::cout << "== model: " << spec.id << "\n";
                const int rc = run_gpu_plan_dry_run(spec.engine_options, false);
                if (rc != 0) worst_rc = rc;
            }
            return worst_rc;
        }

        serve::telemetry::set_device_pci_bus_ids(gpu::device_pci_bus_ids());
        serve::telemetry::set_process_vram_reader(
            [](int device_index) noexcept -> std::optional<uint64_t> {
                try {
                    if (const auto bytes = cuda::process_usage_bytes(device_index)) {
                        return static_cast<uint64_t>(*bytes);
                    }
                } catch (...) {
                }
                return std::nullopt;
            });

        serve::RouterOptions router_opts;
        router_opts.max_loaded_models = f.max_loaded_models;
        router_opts.max_queue_per_model = f.max_queue;
        router_opts.queue_timeout_s = f.queue_timeout_s;
        if (!f.model_cache.empty()) {
            router_opts.ram_park_budget_bytes = parse_model_cache_bytes(f.model_cache);
        }

        auto factory = [](const serve::ModelSpec& spec) -> serve::LoadedModel {
            std::unique_ptr<Engine> eng = open_engine(spec.engine_options);
            text::ChatFormat fmt =
                models::load_chat_format(spec.engine_options.model_path, spec.chat_template_override);
            return serve::LoadedModel{std::move(eng), std::move(fmt)};
        };

        std::unique_ptr<serve::ModelRouter> router;
        LiveStats initial_stats{};
        vision::GridSpec vision_grid{};
        bool has_vision = false;

        if (!multi_model_cli) {
            std::unique_ptr<Engine> engine;
            {
                const std::string load_label =
                    !f.model_id.empty() ? f.model_id : os::path_utf8(base_options.model_path.stem());
                LoadProgressHud loader(show_banner && os::is_tty_stdout(), load_label);
                engine = open_engine(base_options);
            }
            const text::ChatFormat fmt =
                models::load_chat_format(base_options.model_path, f.chat_template);
            initial_stats = engine->live_stats();
            vision_grid = engine->vision_grid();
            has_vision = engine->has_vision();

            serve::ModelSpec spec;
            spec.id = f.model_id.empty() ? std::string(engine->model_id()) : f.model_id;
            spec.engine_options = base_options;
            spec.device_indices = {base_options.device_index};
            spec.max_model_len = f.max_model_len;
            spec.sampling_defaults = default_sampling;
            spec.chat_template_override = f.chat_template;
            specs.push_back(std::move(spec));

            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
            router->adopt_loaded(specs[0].id, std::move(engine), fmt);
        } else if (!lazy_start) {
            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
            const serve::RouterStatus lr = router->load(specs[0].id);
            if (!lr.ok()) throw std::runtime_error("failed to load initial model: " + lr.detail);
            if (auto snap = router->find(specs[0].id); snap && snap->live) {
                initial_stats = *snap->live;
                vision_grid = snap->vision_grid;
                has_vision = snap->has_vision;
            }
        } else {
            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = f.max_queue;
        srv_opts.structured_outputs = structured_outputs_enabled;
        srv_opts.default_effort = serve::normalize_default_effort(f.default_effort);
        srv_opts.thinking_max_tokens = f.thinking_max_tokens;
        srv_opts.thinking_answer_reserve_tokens = f.thinking_answer_reserve_tokens;
        srv_opts.thinking_loop_ngram_tokens = thinking_loop_ngram_tokens;
        srv_opts.thinking_close_note = f.thinking_close_note;
        srv_opts.thinking_loop_note = f.thinking_loop_note;
        srv_opts.api_key = api_key;
        srv_opts.admin_api_key = admin_api_key;
        srv_opts.cache_isolation = base_options.cache_isolation;
        const std::string cors_trimmed(parse::trim_ascii(f.cors_origin));
        srv_opts.cors_origin =
            parse::ascii_lower(cors_trimmed) == "off" ? std::string{} : cors_trimmed;
        srv_opts.max_model_len = f.max_model_len;
        srv_opts.model_id = specs[0].id;
        srv_opts.sampling = multi_model_cli ? specs[0].sampling_defaults : default_sampling;
        srv_opts.lazy_models = lazy_start;
        const bool explicit_vision_off =
            ap.given("--vision") &&
            base_options.overrides.vision_preference == gpu::VisionPreference::off;
        srv_opts.images.enabled = serve::is_multi_model_vision_enabled(
            specs, serve::MultiModelVisionInput{
                       .initial_has_vision = has_vision,
                       .explicit_vision_off = explicit_vision_off,
                       .use_preset = use_preset,
                   });
        srv_opts.images.limits.max_tokens = f.image_max_tokens;
        srv_opts.images.limits.grid = vision_grid;
        srv_opts.images.max_images = f.max_images;
        srv_opts.images.max_total_tokens = f.max_image_tokens;
        srv_opts.zdr = f.zdr;
        srv_opts.admin_host = f.admin_host;
        srv_opts.admin_port = f.admin_port;
        srv_opts.separate_admin_listener = (f.admin_port > 0);
        srv_opts.stats_history_capacity = static_cast<std::size_t>(f.stats_history);
        if (!f.lora_dir.empty()) srv_opts.lora_dir = os::path_from_utf8(f.lora_dir);
        srv_opts.default_lang = resolved_lang;
        srv_opts.rpm_limit = f.rpm_limit;
        srv_opts.tpm_limit = f.tpm_limit;
        srv_opts.http.max_connections = f.max_connections;
        srv_opts.initially_ready = true;

        serve::Server server(*router, srv_opts);
        if (!server.bind(f.host, f.port)) {
            log::error("cannot bind " + f.host + ":" + std::to_string(f.port));
            return 1;
        }

        os::SignalWaiter signals;

        if (!server.model_id().empty()) initial_stats.model_id = server.model_id();
        if (initial_stats.ready_s <= 0.0) {
            initial_stats.ready_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + os::format_http_host_port(f.host, server.port());
        const bool use_hud = f.hud && os::is_tty_stdout();
        if (show_banner && !use_hud && !lazy_start) print_banner(initial_stats, url, has_colour());

        Hud panel;
        if (f.hud && !os::is_tty_stdout()) {
            log::warn("--hud needs a terminal; falling back to per-request log lines");
        } else if (f.hud) {
            serve::ModelRouter* router_ptr = router.get();
            const std::string key_mode = api_key.empty() ? "none" : "required";
            const bool schema_on = structured_outputs_enabled;
            const std::string hud_model_id = server.model_id();
            const int hud_device =
                (!specs.empty() && !specs[0].device_indices.empty()) ? specs[0].device_indices[0]
                                                                     : base_options.device_index;
            panel.start(
                [router_ptr, url, key_mode, schema_on, hud_model_id, resolved_lang,
                 hud_device](HudSnapshot& st) {
                    const std::vector<serve::ModelSnapshot> snaps = router_ptr->list();
                    const HudTarget target = pick_hud_target(snaps, hud_model_id, hud_device);
                    if (target.live.has_value()) st.stats = *target.live;
                    if (!target.model_id.empty()) st.stats.model_id = target.model_id;
                    st.tel = serve::telemetry::sample(target.device_index);
                    st.url = url;
                    st.key_mode = key_mode;
                    st.structured_outputs = schema_on;
                    st.lang = resolved_lang;
                },
                8);
        }

        if (api_key.empty() && !serve::is_loopback_host(f.host)) {
            log::warn("listening on " + f.host +
                      " with no --api-key: anyone able to reach this port can submit prompts "
                      "and spend this GPU");
        } else if (!api_key.empty()) {
            log::info("API key required on protected API/admin routes");
        }
        if (lazy_start) {
            log::info("seppia serve: no model loaded; each of " + std::to_string(specs.size()) +
                      " models loads on its first request url=" + url);
        } else {
            log::info("seppia serve: ready model=" + server.model_id() + " url=" + url +
                      " ready_s=" + std::to_string(initial_stats.ready_s));
        }
        if (multi_model_cli) {
            for (const serve::ModelSpec& spec : specs) {
                log::info("sampling defaults [" + spec.id + "]: " + sampling::describe(spec.sampling_defaults));
            }
        } else {
            log::info("sampling defaults (" + std::string(sampling::label(model_sampling.origin)) +
                      (cli_sampling ? " + CLI flags" : "") + "): " +
                      sampling::describe(srv_opts.sampling));
        }

        bool listened = true;
        std::thread listener([&] {
            try {
                listened = server.listen();
            } catch (...) {
                listened = false;
            }
            signals.trigger();
        });

        (void)signals.wait(-1);
        panel.stop();
        server.start_drain(f.drain_timeout_s);
        if (listener.joinable()) listener.join();

        if (!listened) {
            log::error("listen failed on " + f.host + ":" + std::to_string(server.port()));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        log::error(e.what());
        return 1;
    }
}

}  // namespace seppia::cli
