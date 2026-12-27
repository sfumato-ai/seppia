#include "core/checkpoint.h"
#include "core/os.h"
#include "engine/options.h"
#include "models/common/registry.h"
#include "owner_modifiers.h"
#include "owner_other_adapters.h"
#include "owner_qwen_adapters.h"
#include "owner_shapes.h"
#include "plan_fixtures.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using Family = models::ArchFamily;
using Dense = weights::DenseFormat;
using Expert = weights::ExpertFormat;
using Kv = kv::Format;
using Draft = draft::Kind;
using Vision = gpu::VisionMode;

struct Runtime {
    Family family;
    std::string_view name;
    Draft preferred;
    bool ablation;
    bool overrides;
    bool parking;
};

constexpr auto k_runtimes = std::to_array<Runtime>({
    {Family::inkling2, "inkling2", Draft::dspark, true, true, true},
    {Family::qwen4, "qwen4", Draft::mtp, false, false, true},
    {Family::qwen35, "qwen35", Draft::hybrid, false, false, true},
    {Family::deepseek, "deepseek", Draft::dspark, false, false, true},
    {Family::nemochonk, "nemochonk", Draft::mtp, false, false, true},
    {Family::muse_glimmer, "muse_glimmer", Draft::none, true, false, true},
});

struct Encoding {
    std::string_view name;
    Dense dense;
    std::optional<Expert> expert;
    int group_cols;
    std::size_t group_bytes;
    bool scales = false;
};

constexpr auto k_encodings = std::to_array<Encoding>({
    {"bf16", Dense::bf16, Expert::bf16, 1, 2},
    {"fp8", Dense::fp8, Expert::fp8, 1, 1, true},
    {"int8", Dense::int8, Expert::int8, 1, 1, true},
    {"int4", Dense::int4, std::nullopt, 128, 64, true},
    {"q4_0", Dense::q4_0, Expert::q4_0, 32, 18},
    {"q4_1", Dense::q4_1, Expert::q4_1, 32, 20},
    {"q5_0", Dense::q5_0, Expert::q5_0, 32, 22},
    {"q5_1", Dense::q5_1, Expert::q5_1, 32, 24},
    {"q8_0", Dense::q8_0, Expert::q8_0, 32, 34},
    {"q2_0", Dense::q2_0, Expert::q2_0, 64, 18},
    {"q2_k", Dense::q2_k, Expert::q2_k, 256, 84},
    {"q3_k", Dense::q3_k, Expert::q3_k, 256, 110},
    {"q4_k", Dense::q4_k, Expert::q4_k, 256, 144},
    {"q5_k", Dense::q5_k, Expert::q5_k, 256, 176},
    {"q6_k", Dense::q6_k, Expert::q6_k, 256, 210},
    {"iq4_nl", Dense::iq4_nl, Expert::iq4_nl, 32, 18},
    {"iq4_xs", Dense::iq4_xs, Expert::iq4_xs, 256, 136},
    {"iq1_s", Dense::iq1_s, Expert::iq1_s, 256, 50},
    {"iq1_m", Dense::iq1_m, Expert::iq1_m, 256, 56},
    {"iq2_xxs", Dense::iq2_xxs, Expert::iq2_xxs, 256, 66},
    {"iq2_xs", Dense::iq2_xs, Expert::iq2_xs, 256, 74},
    {"iq2_s", Dense::iq2_s, Expert::iq2_s, 256, 82},
    {"iq3_xxs", Dense::iq3_xxs, Expert::iq3_xxs, 256, 98},
    {"iq3_s", Dense::iq3_s, Expert::iq3_s, 256, 110},
    {"mxfp4", Dense::mxfp4, Expert::mxfp4, 32, 17},
    {"nvfp4", Dense::nvfp4, Expert::nvfp4, 16, 8, true},
    {"mxfp8", Dense::mxfp8, Expert::mxfp8, 32, 32, true},
    {"mxfp8_block32", Dense::mxfp8_block32, Expert::mxfp8_block32, 32, 32, true},
    {"fp8_block", Dense::fp8_block, Expert::fp8_block, 128, 128, true},
    {"exl3", Dense::exl3, Expert::exl3, 128, 0, true},
});

constexpr std::array k_kv{Kv::bf16, Kv::fp8, Kv::int8, Kv::k8v4, Kv::int4, Kv::fp4,
                          Kv::tq4, Kv::tq3, Kv::seal4, Kv::seal42, Kv::seal3, Kv::seal2};
constexpr std::array k_drafts{Draft::none, Draft::dspark, Draft::mtp, Draft::suffix,
                              Draft::dflash2, Draft::hybrid};
constexpr std::array k_towers{Vision::off, Vision::resident, Vision::dynamic};
constexpr std::array k_vision_quant{gpu::VisionFormat::auto_pick, gpu::VisionFormat::bf16,
                                    gpu::VisionFormat::int4, gpu::VisionFormat::int8,
                                    gpu::VisionFormat::fp8, gpu::VisionFormat::mxfp8,
                                    gpu::VisionFormat::nvfp4};

template <class Exception, class Action>
void require_rejection(std::string_view reason, Action&& action) {
    try {
        action();
    } catch (const Exception& e) {
        if (std::string_view(e.what()).find(reason) != std::string_view::npos) return;
        throw;
    }
    test::fail_at(__FILE__, __LINE__, "expected refusal containing " + std::string(reason));
}

void check_registry() {
    const auto families = models::families();
    const auto enabled = std::count_if(families.begin(), families.end(),
                                       [](const auto& f) { return f.caps.has_runtime; });
    SEPPIA_TEST_EQ(static_cast<std::size_t>(enabled), k_runtimes.size());
    for (const auto& row : k_runtimes) {
        const auto* family = models::find_family(row.family);
        SEPPIA_TEST_CHECK(family && family->name == row.name && family->caps.has_runtime);
        SEPPIA_TEST_CHECK(family->default_config && family->probe_footprint && family->probe_vision);
        SEPPIA_TEST_EQ(family->caps.default_drafter, row.preferred);
        SEPPIA_TEST_EQ(family->caps.supports_ablation, row.ablation);
        SEPPIA_TEST_EQ(family->caps.supports_tier_parking, row.parking);
        const auto validate = [&](const weights::Policy& policy, std::string_view rejection) {
            const auto check = [&] {
                models::validate_family_plan(row.family, {}, policy, Dense::bf16);
            };
            if (row.overrides) check();
            else require_rejection<std::invalid_argument>(rejection, check);
        };
        validate({.wproj = {Dense::bf16, Dense::int8}}, "per-layer");
        validate({.wo = {Dense::q4_k, Dense::bf16}}, "per-layer");
        validate({.embed = Dense::q8_0}, "embed override");
        validate({.quant_override_dir = "overlay"}, "--quant-override-dir");
        models::validate_family_plan(row.family, {}, {.head = Dense::q6_k}, Dense::bf16);
        gpu::MemoryPlan peer;
        peer.expert_layers.push_back({.layer = 1, .peer_vram_slots = 1});
        require_rejection<std::invalid_argument>("peer GPU expert", [&] {
            models::validate_family_plan(row.family, peer);
        });
    }
}

void check_encodings() {
    static_assert(k_encodings.size() == weights::k_dense_names.size());
    static_assert(k_encodings.size() - 1 == weights::k_expert_names.size());
    static_assert(k_kv.size() == kv::k_format_names.size());
    static_assert(k_drafts.size() == draft::k_kind_names.size());
    static_assert(k_towers.size() == gpu::k_vision_mode_names.size());
    const auto covered = [](const auto& values, const auto& names) {
        for (const auto& pair : names) {
            SEPPIA_TEST_EQ(std::count(values.begin(), values.end(), pair.second), 1);
        }
        for (auto value : values) {
            const auto matches = [&](const auto& pair) { return pair.second == value; };
            SEPPIA_TEST_CHECK(std::any_of(names.begin(), names.end(), matches));
        }
    };
    covered(k_kv, kv::k_format_names);
    covered(k_drafts, draft::k_kind_names);
    covered(k_towers, gpu::k_vision_mode_names);
    covered(k_vision_quant, gpu::k_vision_format_names);
    SEPPIA_TEST_EQ(gpu::parse_vision("w4a8"), gpu::VisionFormat::int4);
    for (const auto& [name, format] : weights::k_dense_names) {
        const auto matches = [&](const Encoding& e) { return e.dense == format && e.name == name; };
        SEPPIA_TEST_EQ(std::count_if(k_encodings.begin(), k_encodings.end(), matches), 1);
    }
    for (const auto& [name, format] : weights::k_expert_names) {
        const auto matches = [&](const Encoding& e) { return e.expert == format && e.name == name; };
        SEPPIA_TEST_EQ(std::count_if(k_encodings.begin(), k_encodings.end(), matches), 1);
    }
    std::size_t mixed = 0;
    for (const auto& up : k_encodings) {
        SEPPIA_TEST_EQ(weights::parse_dense(up.name), up.dense);
        SEPPIA_TEST_EQ(weights::parse_expert(up.name), up.expert);
        for (const bool override : {false, true}) {
            Options options{};
            if (override) options.overrides.draft = up.dense;
            else {
                options.drafter.weight_format = up.dense;
                options.drafter.weight_format_explicit = true;
            }
            const auto validate = [&] { validate_options(options); };
            if (up.dense == Dense::int4 || up.dense == Dense::int8 || up.dense == Dense::bf16) {
                validate();
            } else {
                require_rejection<std::invalid_argument>("must be int4, int8, or bf16", validate);
            }
        }
        const auto verify = [&](weights::FormatSpec spec) {
            SEPPIA_TEST_EQ(spec.qk, up.group_cols);
            SEPPIA_TEST_EQ(spec.block_bytes, up.group_bytes);
            SEPPIA_TEST_EQ(spec.needs_scales, up.scales);
        };
        verify(weights::dense_spec(up.dense));
        if (!up.expert) continue;
        verify(weights::expert_spec(*up.expert));
        for (const auto& down : k_encodings) {
            if (!down.expert) continue;
            const std::array<float, 4> planes{1.f, 2.f, 3.f, 4.f};
            weights::Expert expert{
                .w13 = &planes[0],
                .w13_scale = up.scales ? &planes[1] : nullptr,
                .w2 = &planes[2],
                .w2_scale = down.scales ? &planes[3] : nullptr,
                .w13_format = *up.expert,
                .w2_format = *down.expert,
                .gate_up = weights::GateUpLayout::split,
            };
            weights::validate_expert(expert, 2048, 512, 256, 8);
            ++mixed;
            for (const bool gate : {true, false}) {
                auto invalid = expert;
                auto& scale = gate ? invalid.w13_scale : invalid.w2_scale;
                if (!scale) continue;
                scale = nullptr;
                if ((gate ? up : down).dense == Dense::exl3) {
                    weights::validate_expert(invalid, 2048, 512, 256, 8);
                    continue;
                }
                require_rejection<std::runtime_error>("missing required expert scales", [&] {
                    weights::validate_expert(invalid, 2048, 512, 256, 8);
                });
            }
        }
    }
    SEPPIA_TEST_EQ(mixed, 29u * 29u);
    std::printf("owner_matrix mixed_expert_descriptors=%zu\n", mixed);
}

bool check_profile(const gpu::Facts& facts, const ModelConfig& config, const gpu::Overrides& request) {
    const auto pick = [&] { return gpu::pick(facts, gpu::Preset::auto_pick, request, config); };
    const bool dense_fp8 = request.dense == Dense::fp8;
    const bool vision_fp8 = request.vision == gpu::VisionFormat::fp8;
    if (facts.cc() == 86 && (dense_fp8 || vision_fp8)) {
        require_rejection<std::invalid_argument>(dense_fp8 ? "unsupported dense" : "unsupported vision",
                                                 pick);
        return false;
    }
    const auto profile = pick();
    SEPPIA_TEST_EQ(profile.precision.dense, *request.dense);
    SEPPIA_TEST_EQ(profile.precision.kv, *request.kv);
    SEPPIA_TEST_EQ(profile.precision.vision, *request.vision);
    SEPPIA_TEST_EQ(profile.drafter, *request.drafter);
    SEPPIA_TEST_EQ(gpu::vision_preference_from_mode(profile.vision_mode),
                   request.vision_preference);
    SEPPIA_TEST_EQ(profile.ctx.mode, request.ctx->mode);
    SEPPIA_TEST_EQ(profile.ctx.tokens, request.ctx->tokens);
    SEPPIA_TEST_EQ(profile.prefill_chunk_tokens, *request.prefill_chunk_tokens);
    SEPPIA_TEST_EQ(profile.is_embed_host, *request.is_embed_host);
    return true;
}

void check_profiles() {
    using test_fixtures::make_device;
    const std::array devices{
        make_device(0, 24, 24000, 8, 6, 82, 936),
        make_device(0, 24, 24000, 8, 9, 128, 1008),
        make_device(0, 32, 32000, 12, 0, 170, 1792),
        make_device(0, 96, 96000, 12, 0, 188, 1792),
    };
    struct Window {
        gpu::CtxLimit ctx;
        int chunk;
    };
    constexpr std::array<Window, 5> windows{{
        {{gpu::CtxMode::fixed, 16}, 1},
        {{gpu::CtxMode::fixed, 4097}, 511},
        {{gpu::CtxMode::fixed, 16384}, 512},
        {{gpu::CtxMode::fixed, 16385}, 513},
        {{gpu::CtxMode::auto_fit, 512000}, 2048},
    }};
    std::vector<gpu::Overrides> requests;
    for (const auto& encoding : k_encodings) {
        for (auto format : k_kv) {
            for (auto draft : k_drafts) {
                for (auto tower : k_towers) {
                    for (auto precision : k_vision_quant) {
                        if (tower == Vision::off && precision != gpu::VisionFormat::auto_pick) continue;
                        requests.push_back({.dense = encoding.dense, .kv = format,
                                            .vision = precision, .drafter = draft,
                                            .vision_preference = gpu::vision_preference_from_mode(tower)});
                    }
                }
            }
        }
    }
    std::size_t hits = 0;
    std::size_t unsupported = 0;
    for (const auto& row : k_runtimes) {
        const auto config = models::find_family(row.family)->default_config();
        for (const auto& dev : devices) {
            const auto pick = [&](const gpu::Overrides& request) {
                return gpu::pick(dev.facts, gpu::Preset::auto_pick, request, config);
            };
            for (int tokens : {-1, 0, 15}) {
                require_rejection<std::invalid_argument>("ctx tokens must be >= 16", [&] {
                    (void)pick({.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, tokens}});
                });
            }
            for (int chunk : {-1, 0}) {
                require_rejection<std::invalid_argument>("prefill_chunk_tokens must be positive", [&] {
                    (void)pick({.prefill_chunk_tokens = chunk});
                });
            }
            for (auto request : requests) {
                for (const auto& [ctx, chunk] : windows) {
                    request.ctx = ctx;
                    request.prefill_chunk_tokens = chunk;
                    for (const bool host : {false, true}) {
                        request.is_embed_host = host;
                        if (check_profile(dev.facts, config, request)) ++hits;
                        else ++unsupported;
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(hits + unsupported, 6u * 4u * 30u * 12u * 6u * 15u * 5u * 2u);
    SEPPIA_TEST_EQ(unsupported, 6u * (15u + 29u * 2u) * 12u * 6u * 5u * 2u);
    std::printf("owner_matrix profile_hits=%zu profile_rejections=%zu\n", hits, unsupported);
}

struct Source {
    std::string_view slot;
    Family family;
    int hidden;
    int layers;
    int vocab;
    std::size_t tensors;
    Draft native;
    bool vision;
    weights::Container container;
    std::string_view witness;
    weights::Storage storage;
    std::vector<std::int64_t> shape;
    std::size_t bytes;
};

// Slots in the release manifest are historical identifiers. Match the raw tensor
// headers and block widths, including the GGUFs with mixed expert storage.
const auto k_sources = std::to_array<Source>({
    {"inkling2_q4km", Family::inkling2, 2304, 24, 201024, 1244, Draft::dspark, true,
     weights::Container::safetensors, "model.llm.layers.0.mlp.experts.w13_weight",
     weights::Storage::u8, {128, 2304, 1152}, 128u * 2304 * 1152},
    {"qwen4_iq4xs", Family::qwen4, 2048, 40, 248320, 912, Draft::mtp, true,
     weights::Container::gguf, "blk.0.ffn_gate_exps.weight", weights::Storage::iq4_xs,
     {2048, 512, 256}, (2048u / 256) * 136 * 512 * 256},
    {"qwen36_fp8_or_nvfp4", Family::qwen35, 2048, 40, 248320, 124468, Draft::mtp, true,
     weights::Container::safetensors, "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
     weights::Storage::u8, {2048, 256}, 2048u * 256},
    {"mistral5_mxfp4", Family::nemochonk, 3072, 40, 262144, 60861, Draft::mtp, true,
     weights::Container::safetensors, "layers.12.experts.0.w1.weight", weights::Storage::u8,
     {4096, 384}, 4096u * 384},
    {"mistral5_q4kxl", Family::nemochonk, 3072, 40, 262144, 1048, Draft::mtp, true,
     weights::Container::gguf, "blk.3.ffn_down_exps.weight", weights::Storage::mxfp4,
     {4096, 768, 512, 1}, (4096u / 32) * 17 * 768 * 512},
    {"deepseek_checkpoint", Family::deepseek, 5120, 40, 129280, 1043, Draft::none, false,
     weights::Container::gguf, "blk.0.ffn_up_exps.weight", weights::Storage::iq1_s,
     {5120, 2304, 384}, (5120u / 256) * 50 * 2304 * 384},
    {"muse_glimmer_checkpoint", Family::muse_glimmer, 6656, 52, 202048, 731, Draft::none, true,
     weights::Container::gguf, "token_embd.weight", weights::Storage::q4_k,
     {6656, 202048}, (6656u / 256) * 144 * 202048},
});

bool supports_kv(Family family, Kv format) {
    if (format == Kv::bf16 || format == Kv::fp8) return true;
    if (family == Family::deepseek) return false;
    return family == Family::inkling2 || format == Kv::int8 || format == Kv::seal2 ||
           format == Kv::seal3 || format == Kv::seal42 || format == Kv::seal4;
}

void check_source(const Source& source, const std::filesystem::path& path,
                  const models::DetectedModel& model) {
    SEPPIA_TEST_EQ(model.family, source.family);
    SEPPIA_TEST_EQ(model.config.hidden, source.hidden);
    SEPPIA_TEST_EQ(model.config.num_layers, source.layers);
    SEPPIA_TEST_EQ(model.config.vocab_size, source.vocab);
    const checkpoint::Bundle bundle(path);
    SEPPIA_TEST_EQ(bundle.container(), source.container);
    SEPPIA_TEST_EQ(bundle.size(), source.tensors);
    const auto& tensor = bundle.require(source.witness);
    SEPPIA_TEST_EQ(tensor.storage, source.storage);
    SEPPIA_TEST_EQ(tensor.shape, source.shape);
    SEPPIA_TEST_EQ(tensor.bytes, source.bytes);
    if (source.family == Family::inkling2) {
        const auto& router = bundle.require("model.llm.layers.0.mlp.gate.weight");
        SEPPIA_TEST_EQ(router.storage, weights::Storage::bf16);
        SEPPIA_TEST_EQ(router.shape, (std::vector<std::int64_t>{128, 2304}));
    }
    if (source.family == Family::qwen4) {
        SEPPIA_TEST_EQ(bundle.require("blk.0.ffn_down_exps.weight").storage, weights::Storage::q4_k);
        SEPPIA_TEST_CHECK(bundle.contains("blk.40.nextn.eh_proj.weight"));
    }
    if (source.family == Family::deepseek) {
        SEPPIA_TEST_CHECK(!bundle.contains("mtp.main_proj.weight"));
        SEPPIA_TEST_CHECK(!bundle.contains("mtp.0.hc_attn.fn.weight"));
    }
    std::printf("owner_matrix source=%s family=%s tensor=%s storage=%u bytes=%zu\n",
                source.slot.data(), models::name_of(model.family).data(), source.witness.data(),
                static_cast<unsigned>(tensor.storage), tensor.bytes);
}

void check_checkpoints(const std::filesystem::path& manifest) {
    const auto document = nlohmann::json::parse(os::read_text(manifest));
    const auto& paths = document.contains("models") ? document.at("models") : document;
    const auto path_for = [&](std::string_view key) {
        const auto path = os::path_from_utf8(paths.at(key).get<std::string>());
        if (!std::filesystem::exists(path)) throw std::runtime_error("missing " + std::string(key));
        return path;
    };
    std::array<std::filesystem::path, k_sources.size()> sources;
    std::transform(k_sources.begin(), k_sources.end(), sources.begin(),
                   [&](const auto& source) { return path_for(source.slot); });
    const auto external = path_for("qwen4_dflash2");
    const auto draft_config = dflash2::load_config(external);
    SEPPIA_TEST_EQ(draft_config.hidden_size, 2048);
    SEPPIA_TEST_EQ(draft_config.vocab_size, 248320);
    PlanHardware hw{{test_fixtures::make_gpu_by_vram(96)}, test_fixtures::make_host(1024, 800)};
    hw.devices[0].supports_nvfp4_gemm = true;
    std::size_t supported = 0;
    std::size_t deferred = 0;
    std::size_t rejected = 0;
    for (std::size_t i = 0; i < k_sources.size(); ++i) {
        const auto& source = k_sources[i];
        const auto& path = sources[i];
        const auto detected = models::detect_model(path);
        check_source(source, path, detected);
        if (source.family == Family::qwen4 || source.family == Family::qwen35) {
            test::owner_qwen_adapters::check(path, detected);
        } else if (source.family != Family::inkling2) {
            const auto& targets = test::owner_other_adapters::k_targets;
            const auto matches = [&](const auto& target) { return target.slot == source.slot; };
            SEPPIA_TEST_EQ(std::count_if(targets.begin(), targets.end(), matches), 1);
            test::owner_other_adapters::check(*std::find_if(targets.begin(), targets.end(), matches),
                                              path, detected);
        }
        Options options{};
        options.model_path = path;
        options.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4097};
        options.overrides.drafter = Draft::none;
        options.overrides.vision_preference = gpu::VisionPreference::off;
        options.overrides.kv = Kv::bf16;
        if (source.family == Family::inkling2) {
            test::owner_modifiers::check(options, detected, hw);
        }
        const auto plan = [&] { return plan_model_memory(options, detected, hw); };
        const auto check = [&](Draft expected) {
            const auto selection = plan();
            const auto& result = selection.plan;
            if (!result.is_feasible) throw std::runtime_error(result.reject_reason);
            SEPPIA_TEST_EQ(result.fitted_ctx_tokens, 4097);
            SEPPIA_TEST_EQ(result.resolved_kv_format, *options.overrides.kv);
            SEPPIA_TEST_EQ(gpu::vision_preference_from_mode(result.vision_mode),
                           options.overrides.vision_preference);
            SEPPIA_TEST_CHECK(result.spec_plan);
            SEPPIA_TEST_EQ(result.spec_plan->kind, expected);
            SEPPIA_TEST_EQ(selection.resolved.profile.drafter, expected);
            SEPPIA_TEST_EQ(result.kv_layout.page_tokens, 16);
            SEPPIA_TEST_CHECK(result.kv_reserved_pages >= 257);
            const bool dflash = expected == Draft::hybrid || expected == Draft::dflash2;
            SEPPIA_TEST_EQ(selection.drafter_measurement_deferred, dflash);
            if (dflash) {
                SEPPIA_TEST_CHECK(selection.has_dflash2_path);
                const auto& settings = selection.resolved.options.drafter;
                SEPPIA_TEST_EQ(settings.weights_path, external);
                SEPPIA_TEST_EQ(settings.weight_format, *options.overrides.draft);
                require_rejection<std::runtime_error>("requires a runtime measurement provider", [&] {
                    (void)build_runtime_config(selection, true);
                });
                ++deferred;
                return;
            }
            const auto runtime = build_runtime_config(selection, true);
            SEPPIA_TEST_EQ(runtime.model.hidden, source.hidden);
            SEPPIA_TEST_EQ(runtime.max_ctx_tokens, 4097);
            SEPPIA_TEST_EQ(runtime.profile.precision.kv, *options.overrides.kv);
            SEPPIA_TEST_EQ(gpu::vision_preference_from_mode(runtime.vision_mode),
                           options.overrides.vision_preference);
            SEPPIA_TEST_EQ(runtime.vision_path.has_value(), runtime.vision_mode != Vision::off);
            ++supported;
        };
        for (auto format : k_kv) {
            options.overrides.kv = format;
            if (supports_kv(source.family, format)) {
                check(Draft::none);
            } else {
                const auto refusal = plan().plan;
                SEPPIA_TEST_CHECK(!refusal.is_feasible);
                const auto reason = std::string("'") + std::string(kv::name_of(format)) +
                                    "' is unsupported by model";
                SEPPIA_TEST_CHECK(refusal.reject_reason.find(reason) != std::string::npos);
                ++rejected;
            }
        }
        options.overrides.kv = Kv::bf16;
        for (auto tower : {Vision::resident, Vision::dynamic}) {
            options.overrides.vision_preference = gpu::vision_preference_from_mode(tower);
            if (source.vision) check(Draft::none);
            else {
                require_rejection<std::invalid_argument>("requested vision unavailable", plan);
                ++rejected;
            }
        }
        options.overrides.vision_preference = gpu::VisionPreference::off;
        options.overrides.drafter = Draft::suffix;
        check(Draft::suffix);
        if (source.native != Draft::none) {
            options.overrides.drafter = source.native;
            check(source.native);
        }
        if (source.family == Family::qwen4) {
            options.overrides.drafter = Draft::dflash2;
            options.drafter.weights_path = external;
            for (auto precision : {Dense::int4, Dense::int8, Dense::bf16}) {
                options.overrides.draft = precision;
                for (bool suffix : {false, true}) {
                    options.drafter.has_dflash2_suffix = suffix;
                    check(suffix ? Draft::hybrid : Draft::dflash2);
                }
            }
        }
    }
    SEPPIA_TEST_EQ(supported + rejected + deferred, 7u * (12u + 2u + 1u) + 5u + 6u);
    SEPPIA_TEST_EQ(rejected, 5u * 5u + 10u + 2u);
    SEPPIA_TEST_EQ(deferred, 6u);
    std::printf("owner_matrix real_sources=%zu host_hits=%zu host_refusals=%zu deferred=%zu\n",
                k_sources.size(), supported, rejected, deferred);
}

}  // namespace

int main(int argc, char** argv) {
    return seppia::test::run("models_owner_matrix", [&] {
        if (argc != 1) {
            if (argc != 3 || std::string_view(argv[1]) != "--manifest") {
                throw std::invalid_argument("usage: test_models_owner_matrix [--manifest path]");
            }
            check_checkpoints(seppia::os::path_from_utf8(argv[2]));
        }
        check_registry();
        check_encodings();
        seppia::test::owner_shapes::check();
        check_profiles();
    });
}
