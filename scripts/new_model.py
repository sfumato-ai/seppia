#!/usr/bin/env python3
"""Canonical model-family scaffold generator for seppia."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent.parent

FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED_FAMILIES: frozenset[str] = frozenset({
    "common",
    "core",
    "cuda",
    "mem",
    "kernels",
    "nn",
    "lora",
    "edit",
    "engine",
    "serve",
    "cli",
    "text",
    "tier",
    "gpu",
    "weights",
    "image",
    "unknown",
    "test",
    "tests",
    "default",
    "std",
})


@dataclass(frozen=True)
class ScaffoldSpec:
    family: str
    arch: str
    drafter: str
    vision: bool
    multi_phase_forward: bool

    @property
    def is_moe(self) -> bool:
        return self.arch == "moe"

    @property
    def has_spec(self) -> bool:
        return self.drafter != "none"


def validate_family_name(family: str) -> str | None:
    if not FAMILY_RE.fullmatch(family):
        return f"invalid family name '{family}': must match ^[a-z][a-z0-9_]*$"
    if family in RESERVED_FAMILIES:
        return f"reserved family name '{family}': choose a distinct model family identifier"
    return None


def _unit(includes: list[str], std_includes: list[str], family: str, body: str, header: bool = False) -> str:
    blocks: list[str] = []
    if header:
        blocks.append("#pragma once")
    if includes:
        blocks.append("\n".join(f'#include "{inc}"' for inc in includes))
    if std_includes:
        blocks.append("\n".join(f"#include <{inc}>" for inc in std_includes))
    ns_body = dedent(body).strip()
    blocks.append(f"namespace seppia::models::{family} {{\n\n{ns_body}\n\n}}  // namespace seppia::models::{family}")
    return "\n\n".join(blocks) + "\n"


def _arch_h(spec: ScaffoldSpec) -> str:
    moe_fields = (
        "\n    int experts = 64;\n    int top_k = 8;\n    int shared_inter_size = 1024;"
        if spec.is_moe
        else ""
    )
    moe_defaults = (
        "\n    cfg.experts = 64;\n    cfg.top_k = 8;\n    cfg.shared_inter_size = 1024;"
        if spec.is_moe
        else ""
    )
    body = (
        f'inline constexpr std::string_view k_family_name = "{spec.family}";\n'
        "inline constexpr int k_default_hidden = 4096;\n"
        "inline constexpr int k_default_layers = 32;\n"
        "inline constexpr int k_default_q_heads = 32;\n"
        "inline constexpr int k_default_kv_heads = 8;\n"
        "inline constexpr int k_default_head_dim = 128;\n"
        "inline constexpr int k_default_inter_size = 11008;\n"
        "inline constexpr int k_default_vocab_size = 128000;\n\n"
        "struct ArchParams {\n"
        "    int hidden = k_default_hidden;\n"
        "    int num_layers = k_default_layers;\n"
        "    int q_heads = k_default_q_heads;\n"
        "    int kv_heads = k_default_kv_heads;\n"
        "    int head_dim = k_default_head_dim;\n"
        "    int inter_size = k_default_inter_size;\n"
        f"    int vocab_size = k_default_vocab_size;{moe_fields}\n"
        "};\n\n"
        "constexpr ModelConfig default_model_config() noexcept {\n"
        "    ModelConfig cfg{};\n"
        "    cfg.hidden = k_default_hidden;\n"
        "    cfg.num_layers = k_default_layers;\n"
        "    cfg.num_visits = k_default_layers;\n"
        "    cfg.full_visits = k_default_layers;\n"
        "    cfg.q_heads = k_default_q_heads;\n"
        "    cfg.kv_heads = k_default_kv_heads;\n"
        "    cfg.head_dim = k_default_head_dim;\n"
        "    cfg.rotary_dim = k_default_head_dim;\n"
        "    cfg.inter_size = k_default_inter_size;\n"
        f"    cfg.vocab_size = k_default_vocab_size;{moe_defaults}\n"
        "    return cfg;\n"
        "}\n\n"
        "inline constexpr int k_max_decode_m = 8;\n"
        "inline constexpr mem::WarmFlags k_base_warm_flags =\n"
        "    mem::k_warm_second_slot | mem::k_warm_topk_verify | mem::k_warm_seal_after;\n\n"
        "constexpr mem::WarmGraphProfile warm_graph_profile(\n"
        "    const mem::WarmGraphProfileInput& in) noexcept {\n"
        "    mem::WarmFlags flags = k_base_warm_flags;\n"
        "    if (in.fast_head) flags |= mem::k_warm_fast_head;\n"
        "    if (in.record_taps) flags |= mem::k_warm_record_taps;\n"
        "    if (in.use_trees) flags |= mem::k_warm_trees;\n"
        "    return mem::WarmGraphProfile{\n"
        "        .flags = flags,\n"
        "        .max_decode_m = k_max_decode_m,\n"
        "    };\n"
        "}"
    )
    return _unit(["mem/graph_cost.h", "seppia/model_config.h"], ["string_view"], spec.family, body, header=True)


def _probe_h(spec: ScaffoldSpec) -> str:
    return _unit(["models/common/registry.h"], [], spec.family, "const Family& family() noexcept;", header=True)


def _probe_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    json_body = (
        '    const nlohmann::json& text = view.text;\n'
        '    cfg.experts = json_int(text, "num_local_experts", cfg.experts);\n'
        '    cfg.top_k = json_int(text, "num_experts_per_tok", cfg.top_k);\n'
        '    cfg.shared_inter_size = json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);\n'
        if spec.is_moe
        else ""
    )
    gguf_sig = (
        "const gguf::File& file, std::string_view pfx, ModelConfig& cfg"
        if spec.is_moe
        else "const gguf::File&, std::string_view, ModelConfig& cfg"
    )
    gguf_body = (
        '    cfg.experts = gguf_int(file, pfx, "expert_count", cfg.experts);\n'
        '    cfg.top_k = gguf_int(file, pfx, "expert_used_count", cfg.top_k);\n'
        '    cfg.shared_inter_size = gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);\n'
        if spec.is_moe
        else ""
    )
    default_drafter = {
        "mtp": "spec::Kind::mtp",
        "dspark": "spec::Kind::dspark",
        "dflash2": "spec::Kind::none",
        "none": "spec::Kind::none",
    }[spec.drafter]
    requires_mtp = "true" if spec.drafter in ("mtp", "dspark") else "false"
    drafter_mask_args = {
        "mtp": "spec::Kind::none, spec::Kind::mtp, spec::Kind::suffix, spec::Kind::hybrid",
        "dspark": "spec::Kind::none, spec::Kind::dspark, spec::Kind::suffix, spec::Kind::hybrid",
        "dflash2": "spec::Kind::none, spec::Kind::dflash2, spec::Kind::suffix, spec::Kind::hybrid",
        "none": "spec::Kind::none, spec::Kind::suffix",
    }[spec.drafter]
    vision_resident = "true" if spec.vision else "false"
    vision_probe_fn = (
        "vision::Layout probe_vision_layout(const checkpoint::Bundle&,\n"
        "                                   const FootprintProbeInput&) {\n"
        "    return {};\n"
        "}\n\n"
        if spec.vision
        else ""
    )
    vision_probe_field = "        .probe_vision = &probe_vision_layout,\n" if spec.vision else ""
    body = (
        "namespace {\n\n"
        "constexpr TensorNamingSchema k_schema = standard_tensor_schema();\n\n"
        "bool matches_arch(std::string_view lower_arch) noexcept {\n"
        f'    return lower_arch.find("{f}") != std::string_view::npos;\n'
        "}\n\n"
        "ModelConfig default_config() noexcept {\n"
        "    return default_model_config();\n"
        "}\n\n"
        "void parse_json(const JsonProbeView& view, ModelConfig& cfg) {\n"
        f"{json_body}"
        "    finalize_standard_transformer(&view, cfg);\n"
        "}\n\n"
        f"void parse_gguf({gguf_sig}) {{\n"
        f"{gguf_body}"
        "    finalize_standard_transformer(nullptr, cfg);\n"
        "}\n\n"
        f"{vision_probe_fn}"
        "gpu::ModelFootprint compute_footprint(const FootprintProbeInput& in) {\n"
        "    FootprintProbeInput eff = in;\n"
        "    if (eff.config.hidden == 0) eff.config = default_config();\n"
        "    gpu::ModelFootprint fp = probe_standard_footprint(eff, k_schema);\n"
        "    finalize_family_footprint(\n"
        "        fp,\n"
        "        FamilyFootprintSpec{\n"
        "            .kv_layout = KvLayoutKind::gqa_qsa,\n"
        "            .supported_kv_mask = static_cast<std::uint32_t>(k_gqa_kv_mask),\n"
        "            .prefer_default_kv = true,\n"
        "        },\n"
        "        eff);\n"
        "    fp.warm_graphs = warm_graph_profile({\n"
        "        .has_drafter = in.has_drafter,\n"
        "        .record_taps = in.has_drafter && fp.drafter.tap_count > 0,\n"
        "    });\n"
        "    return fp;\n"
        "}\n\n"
        "}  // namespace\n\n"
        "const Family& family() noexcept {\n"
        "    static constexpr Family k_family{\n"
        f"        .id = ArchFamily::{f},\n"
        f'        .name = "{f}",\n'
        "        .matches_arch = &matches_arch,\n"
        "        .default_config = &default_config,\n"
        "        .parse_json = &parse_json,\n"
        "        .parse_gguf = &parse_gguf,\n"
        "        .chat_dialect = &chat_dialect,\n"
        "        .probe_footprint = &compute_footprint,\n"
        "        .warm_graph_profile = &warm_graph_profile,\n"
        "        .caps =\n"
        "            FamilyCaps{\n"
        "                .has_runtime = true,\n"
        "                .supports_lora = true,\n"
        "                .supports_logprobs = true,\n"
        f"                .default_drafter = {default_drafter},\n"
        f"                .default_drafter_requires_mtp = {requires_mtp},\n"
        "                .supported_kv_mask = k_gqa_kv_mask,\n"
        f"                .supported_drafter_mask = drafter_mask({drafter_mask_args}),\n"
        "                .supports_peer_vram_experts = false,\n"
        "                .supports_ablation = false,\n"
        f"                .supports_vision_resident = {vision_resident},\n"
        "                .max_verify_nodes = 16,\n"
        "                .batch =\n"
        "                    nn::BatchSpec{\n"
        "                        .max_slots = 1,\n"
        "                        .recommended_max_slots = 1,\n"
        "                    },\n"
        "            },\n"
        f"{vision_probe_field}"
        "    };\n"
        "    return k_family;\n"
        "}"
    )
    return (
        f'#include "models/{f}/probe.h"\n\n'
        + _unit(
            [
                "models/common/footprint.h",
                "models/common/probe.h",
                f"models/{f}/arch.h",
                f"models/{f}/prompt.h",
            ],
            ["string_view"],
            f,
            body,
        )
    )


def _prompt_h(spec: ScaffoldSpec) -> str:
    body = """\
        inline constexpr std::string_view k_turn_start = "<|im_start|>";
        inline constexpr std::string_view k_turn_end = "<|im_end|>";

        const text::ChatDialect& chat_dialect() noexcept;
    """
    return _unit(["text/chat.h"], ["string_view"], spec.family, body, header=True)


def _prompt_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    body = f"""\
        const text::ChatDialect& chat_dialect() noexcept {{
            static const text::ChatDialect k_dialect = [] {{
                text::ChatDialect d{{}};
                d.name = "{f}";
                return d;
            }}();
            return k_dialect;
        }}
    """
    return _unit([f"models/{f}/prompt.h"], [], f, body)


def _names_h(spec: ScaffoldSpec) -> str:
    body = """\
        struct MappedKey {
            std::string canonical;
            int layer_idx = -1;
            bool is_scale = false;
        };

        bool is_ignored_key(std::string_view key) noexcept;

        std::optional<MappedKey> map_key(std::string_view key, const ArchParams& params);
    """
    return _unit([f"models/{spec.family}/arch.h"], ["optional", "string", "string_view"], spec.family, body, header=True)


def _names_cpp(spec: ScaffoldSpec) -> str:
    body = """\
        bool is_ignored_key(std::string_view key) noexcept {
            return key.ends_with(".rotary_emb.inv_freq");
        }

        std::optional<MappedKey> map_key(std::string_view key, const ArchParams&) {
            if (key.empty() || is_ignored_key(key)) return std::nullopt;
            return MappedKey{.canonical = std::string(key), .layer_idx = -1, .is_scale = false};
        }
    """
    return _unit([f"models/{spec.family}/names.h"], ["string", "string_view"], spec.family, body)


def _family_h(spec: ScaffoldSpec) -> str:
    return _unit([], [], spec.family, "void register_family();", header=True)


def _internal_h(spec: ScaffoldSpec) -> str:
    f = spec.family
    incs = [
        "cuda/arena.h",
        "cuda/graph_cache.h",
        "cuda/stream.h",
        "models/common/kv_lifecycle.h",
        "models/common/model.h",
        "models/common/step.h",
        "models/common/warm.h",
        f"models/{f}/arch.h",
        f"models/{f}/probe.h",
        "nn/batch.h",
        "nn/ctx.h",
        "nn/dispatch.h",
        "nn/head.h",
        "nn/norm.h",
        "nn/pruned_head.h",
        "seppia/function_ref.h",
    ]
    if spec.is_moe:
        incs.extend(["models/common/spill_moe.h", "nn/moe.h"])
    else:
        incs.append("nn/mlp.h")
    if spec.drafter in ("mtp", "dspark"):
        incs.append(f"models/{f}/{spec.drafter}.h")
    if spec.has_spec:
        incs.extend(["spec/pending_commits.h", "spec/verify.h"])
    if spec.vision:
        incs.append(f"models/{f}/vision.h")
    incs.sort()

    block_ffn = "    nn::MoE moe{};\n    bool use_spill_moe = false;" if spec.is_moe else "    nn::Mlp mlp{};"
    state_extra: list[str] = []
    if spec.is_moe:
        state_extra.append("    std::unique_ptr<SpillMoe> spill_moe;")
    if spec.has_spec:
        state_extra.append("    spec::PendingCommits pending_commits{};")
    if spec.drafter == "dspark":
        state_extra.append("    std::unique_ptr<Dspark> dspark;")
    if spec.vision:
        state_extra.append("    std::unique_ptr<VisionEncoder> vision;")
    state_extra_block = ("\n" + "\n".join(state_extra)) if state_extra else ""

    spec_decl = (
        "    std::unique_ptr<spec::Drafter> make_native_drafter(\n"
        "        spec::Kind kind, const spec::Settings& settings, int max_ctx_tokens) override;\n"
        if spec.has_spec
        else ""
    )
    run_spec_decl = (
        "    spec::Stats run_spec_decode(\n"
        "        const models::SpecRequest& req,\n"
        "        FunctionRef<bool(std::span<const int32_t>)> on_tokens) override;\n"
        if spec.has_spec
        else "    spec::Stats run_spec_decode(\n"
        "        const models::SpecRequest&,\n"
        "        FunctionRef<bool(std::span<const int32_t>)>) override {\n"
        "        return {};\n"
        "    }\n"
    )

    body = (
        "struct BlockWeights {\n"
        "    nn::RmsNorm<__nv_bfloat16> input_norm{};\n"
        "    nn::RmsNorm<__nv_bfloat16> post_norm{};\n"
        f"{block_ffn}\n"
        "};\n\n"
        "struct Weights {\n"
        "    ArchParams params{};\n"
        "    weights::Dense lm_head{};\n"
        "    std::vector<BlockWeights> blocks;\n"
        "};\n\n"
        "struct State {\n"
        "    cuda::Arena scratch;\n"
        "    models::PagedKv kv;\n"
        "    models::KvSlots slots{};\n"
        "    nn::PrunedHead pruned_head{};\n"
        f"    int max_ctx_tokens = 0;{state_extra_block}\n"
        "};\n\n"
        "class Model final : public models::Model {\n"
        "  public:\n"
        "    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);\n"
        "    ~Model() override = default;\n\n"
        "    void prefill(std::span<const PrefillRequest> reqs,\n"
        "                 std::span<PrefillOut> out,\n"
        "                 spec::Drafter* drafter = nullptr) override;\n"
        "    nn::BatchOut step_batch(const nn::BatchRequest&) override { return {}; }\n"
        "    const float* step_logits(std::span<const int32_t> tokens, int pos_tokens) override;\n"
        "    nn::SlotSample sample_logits(const models::SampleRequest&) override { return {}; }\n"
        "    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}\n"
        f"{run_spec_decl}"
        f"{spec_decl}"
        "    void bind_drafter(spec::Drafter* drafter) override;\n"
        "    void init_batch_pool(const mem::PoolConfig&) override {}\n"
        "    void warm_graphs(std::span<const int> slot_buckets,\n"
        "                     std::span<const int> verify_row_buckets,\n"
        "                     std::size_t vram_floor_bytes = 0) override;\n"
        "    void clear_caches(bool graphs_only = false) override {\n"
        "        step_graphs_.clear(stream_.get());\n"
        "        if (!graphs_only && drafter_) drafter_->clear_caches();\n"
        "    }\n"
        "    int resize_kv(const models::KvResizeRequest& req) override;\n"
        "    void reset_slot(int32_t slot_id) override;\n"
        "    void copy_slot(nn::SlotRef, nn::SlotRef) override {}\n"
        "    void update_kv_pages(const models::KvPageOp&) override {}\n"
        "    bool describe_state_bundle(std::span<const int32_t>, std::optional<nn::SlotRef>,\n"
        "                               StateBundle& out_bundle,\n"
        "                               Stream = nullptr) override {\n"
        "        out_bundle = StateBundle{};\n"
        "        return false;\n"
        "    }\n"
        "    bool restore_slot_state(nn::SlotRef, std::span<const int32_t> metadata,\n"
        "                            Stream = nullptr) override {\n"
        "        return metadata.empty();\n"
        "    }\n\n"
        "    void load_weights();\n"
        "    void init_state();\n"
        "    void sync_info();\n"
        "    nn::LmHead make_lm_head() const noexcept;\n"
        "    void forward_step(nn::Ctx& c, int rows);\n\n"
        "  private:\n"
        "    RuntimeConfig cfg_{};\n"
        "    weights::edit::Plan edit_plan_{};\n"
        "    cuda::OwnedStream stream_{};\n"
        "    spec::Drafter* drafter_ = nullptr;\n"
        "    cuda::GraphCache<nn::StepKey> step_graphs_{64};\n"
        "    Weights weights_{};\n"
        "    State state_{};\n"
        "};"
    )
    return _unit(incs, ["cstddef", "cstdint", "memory", "span", "string_view", "vector"], f, body, header=True)


def _family_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    is_moe = "true" if spec.is_moe else "false"
    body = f"""\
        Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
            : cfg_(cfg), edit_plan_(std::move(edit_plan)), stream_(cuda::OwnedStream::create()) {{
            load_weights();
            init_state();
            init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs, false,
                            {is_moe});
        }}

        void register_family() {{
            register_factory(ArchFamily::{f},
                             [](const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
                                 -> std::unique_ptr<models::Model> {{
                                 return std::make_unique<Model>(cfg, std::move(edit_plan));
                             }});
        }}
    """
    return (
        f'#include "models/{f}/{f}.h"\n\n'
        + _unit(["models/common/registry.h", f"models/{f}/internal.h"], ["memory", "utility"], f, body)
    )


def _load_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    incs = [f"models/{f}/internal.h", "models/common/loader.h", f"models/{f}/names.h", "core/check.h"]
    moe_line = (
        "\n    const bool is_spilled = cfg_.memory_plan.has_spilled_experts;\n"
        "    (void)is_spilled;"
        if spec.is_moe
        else ""
    )
    body = (
        "void Model::load_weights() {\n"
        f'    SEPPIA_CHECK(!cfg_.model_path.empty(), "{f}: empty model_path");\n'
        "    weights_.params.hidden = cfg_.model.hidden > 0 ? cfg_.model.hidden : k_default_hidden;\n"
        "    weights_.params.num_layers =\n"
        "        cfg_.model.num_layers > 0 ? cfg_.model.num_layers : k_default_layers;\n"
        f"    weights_.blocks.resize(static_cast<std::size_t>(weights_.params.num_layers));{moe_line}\n"
        "}"
    )
    return _unit(incs, [], f, body)


def _state_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    has_vision = "state_.vision != nullptr" if spec.vision else "false"
    body = f"""\
        void Model::sync_info() {{
            info_.config = &cfg_.model;
            info_.facts = cfg_.facts;
            info_.paths = cfg_.profile.precision.paths;
            info_.stream = stream_.get();
            info_.edit_plan = &edit_plan_;
            info_.resolved_policy = &cfg_.policy;
            info_.family_name = k_family_name;
            info_.default_model_id = k_family_name;
            info_.caps = family().caps;
            info_.vocab_size = cfg_.model.vocab_size;
            info_.logits_row_stride = cfg_.model.vocab_size;
            info_.max_ctx_tokens = state_.max_ctx_tokens;
            info_.kv_format = cfg_.memory_plan.resolved_kv_format;
            info_.has_vision = {has_vision};
            info_.has_drafter = drafter_ != nullptr;
            nn::BatchSpec s{{}};
            s.max_slots = 1;
            s.max_neural_spec_slots =
                (drafter_ != nullptr)
                    ? std::min(s.max_slots, drafter_->slot_caps().max_neural_slots)
                    : 0;
            info_.batch_spec = s;
            kv_pool_ = &state_.kv;
            set_kv_memory_stats(state_.kv.kv_memory_stats());
        }}

        void Model::bind_drafter(spec::Drafter* drafter) {{
            drafter_ = drafter;
            sync_info();
        }}

        void Model::init_state() {{
            SEPPIA_CHECK(cfg_.max_ctx_tokens > 0, "{f}: max_ctx_tokens must be positive");
            state_.max_ctx_tokens = cfg_.max_ctx_tokens;
            nn::Ctx mc = nn::Ctx::measure();
            forward_step(mc, 1);
            state_.scratch.resize(mc.total_bytes(), stream_.get());
            sync_info();
        }}

        int Model::resize_kv(const models::KvResizeRequest& req) {{
            if (req.mode == models::KvResizeMode::clamp_ctx) {{
                if (req.target > 0 && req.target < state_.max_ctx_tokens) {{
                    state_.max_ctx_tokens = req.target;
                    info_.max_ctx_tokens = state_.max_ctx_tokens;
                }}
            }}
            return info_.batch_spec.mapped_kv_pages;
        }}

        void Model::warm_graphs(std::span<const int> slot_buckets,
                                std::span<const int> verify_row_buckets,
                                std::size_t vram_floor_bytes) {{
            models::WarmFlags warm_flags = k_base_warm_flags;
            if (cfg_.use_cuda_graphs) warm_flags |= models::k_warm_graphs_enabled;
            warm_flags |= models::k_warm_pool_ready;
            const mem::WarmGraphProfile profile = warm_graph_profile({{
                .fast_head = false,
                .has_drafter = drafter_ != nullptr,
            }});
            const std::size_t need_entries = mem::step_graph_cache_capacity(
                mem::count_warm_graphs(profile, mem::PoolConfig{{.max_slots = 1}},
                                       drafter_ != nullptr),
                false);
            if (need_entries > step_graphs_.max_entries()) {{
                step_graphs_.set_max_entries(need_entries);
            }}
            const models::WarmGraphPlan plan{{
                .flags = warm_flags,
                .max_slots = 1,
                .max_verify_rows = 0,
                .max_decode_m = k_max_decode_m,
                .vram_floor_bytes = vram_floor_bytes,
            }};
            models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets,
                                        verify_row_buckets);
        }}

        void Model::reset_slot(int32_t slot_id) {{
            const int32_t resolved = (slot_id == models::Model::k_all_slots) ? 0 : slot_id;
            SEPPIA_CHECK(resolved >= 0, "{f}: negative slot_id");
            state_.slots.clear_slot(resolved);
        }}
    """
    return _unit([f"models/{f}/internal.h", "core/check.h"], ["algorithm"], f, body)


def _forward_step_fn(spec: ScaffoldSpec) -> str:
    f = spec.family
    moe_chunk_line = (
        "\n    const kernels::MoeShape moe_shape{\n"
        "        .hidden = weights_.params.hidden,\n"
        "        .inter = weights_.params.inter_size,\n"
        "        .experts = weights_.params.experts,\n"
        "        .top_k = weights_.params.top_k,\n"
        "    };\n"
        "    const int moe_chunk = kernels::moe::decode_chunk_limit(weights::Expert{}, moe_shape);\n"
        "    (void)moe_chunk;"
        if spec.is_moe
        else ""
    )
    return (
        "nn::LmHead Model::make_lm_head() const noexcept {\n"
        "    return nn::LmHead{\n"
        "        .w = weights_.lm_head,\n"
        "        .facts = &cfg_.facts,\n"
        "        .paths = &cfg_.profile.precision.paths,\n"
        "    };\n"
        "}\n\n"
        "void Model::forward_step(nn::Ctx& c, int rows) {\n"
        f'    SEPPIA_CHECK(rows > 0, "{f}: forward_step requires positive rows");\n'
        "    auto scope = c.scope();\n"
        "    (void)scope;\n"
        "    const nn::LmHead head = make_lm_head();\n"
        f"    (void)head;{moe_chunk_line}\n"
        "}"
    )


def _prefill_fn() -> str:
    return (
        "void Model::prefill(std::span<const PrefillRequest> reqs,\n"
        "                    std::span<PrefillOut> out, spec::Drafter*) {\n"
        "    for (std::size_t i = 0; i < reqs.size(); ++i) {\n"
        "        const int rows = static_cast<int>(reqs[i].tokens.size());\n"
        "        if (rows <= 0) {\n"
        "            out[i] = PrefillOut{};\n"
        "            continue;\n"
        "        }\n"
        "        nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());\n"
        "        forward_step(ctx, rows);\n"
        "        out[i] = PrefillOut{.last_logits_dev = nullptr, .processed_tokens = rows, .cancelled = false};\n"
        "    }\n"
        "}"
    )


def _decode_fn(f: str) -> str:
    return (
        "const float* Model::step_logits(std::span<const int32_t> tokens, int pos_tokens) {\n"
        f'    SEPPIA_CHECK(!tokens.empty(), "{f}: empty step_logits tokens");\n'
        f'    SEPPIA_CHECK(pos_tokens >= 0, "{f}: negative decode position");\n'
        "    nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());\n"
        "    forward_step(ctx, static_cast<int>(tokens.size()));\n"
        "    return nullptr;\n"
        "}"
    )


def _forward_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    body = "\n\n".join([_forward_step_fn(spec), _prefill_fn(), _decode_fn(f)])
    return _unit([f"models/{f}/internal.h", "core/check.h"], [], f, body)


def _decode_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    body = "\n\n".join([_forward_step_fn(spec), _decode_fn(f)])
    return _unit([f"models/{f}/internal.h", "core/check.h"], [], f, body)


def _prefill_cpp(spec: ScaffoldSpec) -> str:
    return _unit([f"models/{spec.family}/internal.h"], [], spec.family, _prefill_fn())


def _drafter_h(spec: ScaffoldSpec, kind: str) -> str:
    if kind == "mtp":
        incs = [
            "nn/ctx.h",
            "seppia/spec.h",
            "spec/mtp.h",
            "spec/suffix_hybrid.h",
        ]
        body = (
            "class Model;\n\n"
            "class MtpBackend final : public spec::MtpBackend {\n"
            "  public:\n"
            "    void load_weights(const std::filesystem::path& model_path);\n"
            "    void forward_step(nn::Ctx& c, int rows);\n"
            "    spec::MtpBackendDesc describe() const noexcept override { return {}; }\n"
            "    void step(nn::Ctx& c, const spec::MtpStepRequest& req) override {\n"
            "        forward_step(c, req.rows);\n"
            "    }\n"
            "    void clear_caches() override {}\n"
            "};\n\n"
            "std::unique_ptr<spec::Drafter> make_mtp_drafter(\n"
            "    Model& rt, const spec::Settings& settings, int max_ctx_tokens);\n"
            "std::unique_ptr<spec::Drafter> make_mtp_hybrid_drafter(\n"
            "    Model& rt, const spec::Settings& settings, int max_ctx_tokens);"
        )
        return _unit(incs, ["filesystem", "memory"], spec.family, body, header=True)

    body = (
        "class Dspark {\n"
        "  public:\n"
        "    void load_weights(const std::filesystem::path& drafter_path);\n"
        "    void forward_step(nn::Ctx& c, int rows);\n"
        "    void clear_caches();\n"
        "};"
    )
    return _unit(["nn/ctx.h"], ["filesystem"], spec.family, body, header=True)


def _drafter_load_cpp(spec: ScaffoldSpec, kind: str) -> str:
    f = spec.family
    if kind == "mtp":
        body = (
            "void MtpBackend::load_weights(const std::filesystem::path& model_path) {\n"
            f'    SEPPIA_CHECK(!model_path.empty(), "{f}: empty mtp model_path");\n'
            "    for (int m : spec::mtp_kv_scratch_probe_tokens(spec::k_mtp_max_batch_observe_rows)) {\n"
            "        nn::Ctx mc = nn::Ctx::measure();\n"
            "        forward_step(mc, m);\n"
            "    }\n"
            "}"
        )
        return _unit([f"models/{f}/mtp.h", "core/check.h"], [], f, body)

    body = (
        "void Dspark::load_weights(const std::filesystem::path& drafter_path) {\n"
        f'    SEPPIA_CHECK(!drafter_path.empty(), "{f}: empty dspark drafter_path");\n'
        "}\n\n"
        "void Dspark::clear_caches() {\n"
        "}"
    )
    return _unit([f"models/{f}/dspark.h", "core/check.h"], [], f, body)


def _drafter_forward_cpp(spec: ScaffoldSpec, kind: str) -> str:
    f = spec.family
    if kind == "mtp":
        body = (
            "void MtpBackend::forward_step(nn::Ctx& c, int rows) {\n"
            f'    SEPPIA_CHECK(rows > 0, "{f}: mtp forward_step requires positive rows");\n'
            "    auto scope = c.scope();\n"
            "    (void)scope;\n"
            "}\n\n"
            "std::unique_ptr<spec::Drafter> make_mtp_drafter(\n"
            "    Model& rt, const spec::Settings&, int max_ctx_tokens) {\n"
            "    return std::make_unique<spec::MtpDrafter>(\n"
            "        std::make_unique<MtpBackend>(), max_ctx_tokens, rt.stream());\n"
            "}\n\n"
            "std::unique_ptr<spec::Drafter> make_mtp_hybrid_drafter(\n"
            "    Model& rt, const spec::Settings& settings, int max_ctx_tokens) {\n"
            "    constexpr spec::HybridConfig k_cfg{.use_cost_bypass = true};\n"
            "    auto neural = make_mtp_drafter(rt, settings, max_ctx_tokens);\n"
            "    return std::make_unique<spec::SuffixHybridDrafter>(\n"
            f'        std::move(neural), "{f} MTP+Suffix", "{f}_mtp_hybrid", k_cfg, settings,\n'
            "        max_ctx_tokens, 0);\n"
            "}"
        )
        return _unit([f"models/{f}/internal.h", f"models/{f}/mtp.h", "core/check.h"], ["memory", "utility"], f, body)

    body = (
        "void Dspark::forward_step(nn::Ctx& c, int rows) {\n"
        f'    SEPPIA_CHECK(rows > 0, "{f}: dspark forward_step requires positive rows");\n'
        "    auto scope = c.scope();\n"
        "    (void)scope;\n"
        "}"
    )
    return _unit([f"models/{f}/dspark.h", "core/check.h"], [], f, body)


def _spec_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    incs = [f"models/{f}/internal.h", "spec/verify.h"]
    if spec.drafter == "dflash2":
        incs.append("spec/dflash2/dflash2.h")
        init_body = "    (void)kind;\n    (void)settings;\n    (void)max_ctx_tokens;\n    return nullptr;"
    elif spec.drafter == "mtp":
        init_body = (
            "    if (kind == spec::Kind::hybrid) {\n"
            "        return make_mtp_hybrid_drafter(*this, settings, max_ctx_tokens);\n"
            "    }\n"
            "    return make_mtp_drafter(*this, settings, max_ctx_tokens);"
        )
    else:
        init_body = (
            "    (void)kind;\n"
            "    (void)settings;\n"
            "    (void)max_ctx_tokens;\n"
            "    if (!state_.dspark) {\n"
            "        state_.dspark = std::make_unique<Dspark>();\n"
            "        state_.dspark->load_weights(cfg_.model_path);\n"
            "    }\n"
            "    return nullptr;"
        )
    body = (
        "namespace {\n\n"
        "struct FamilyVerify final : spec::VerifyModel {\n"
        "    Model& rt;\n"
        "    explicit FamilyVerify(Model& m) noexcept : rt(m) {}\n"
        "    spec::VerifyMode mode(const Sampling&, bool, const spec::Drafter&, int, int) override {\n"
        "        return {};\n"
        "    }\n"
        "    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,\n"
        "                                        spec::Drafter&) override {\n"
        "        (void)rt.step_logits(req.tokens, req.pos);\n"
        "        return {};\n"
        "    }\n"
        "    void commit_or_rollback(const spec::StateCommit&) override {}\n"
        "};\n\n"
        "}  // namespace\n\n"
        "std::unique_ptr<spec::Drafter> Model::make_native_drafter(\n"
        "    spec::Kind kind, const spec::Settings& settings, int max_ctx_tokens) {\n"
        f"{init_body}\n"
        "}\n\n"
        "spec::Stats Model::run_spec_decode(\n"
        "    const models::SpecRequest& req,\n"
        "    FunctionRef<bool(std::span<const int32_t>)> on_tokens) {\n"
        "    FamilyVerify vm(*this);\n"
        "    const spec::VerifyConfig cfg{\n"
        "        .stream = stream_.get(),\n"
        "        .vocab_size = cfg_.model.vocab_size,\n"
        "        .max_ctx_tokens = state_.max_ctx_tokens,\n"
        "    };\n"
        "    return spec::Verify::run(vm, cfg, req.first_logits_dev, req.start_pos,\n"
        "                             req.max_new_tokens, req.sampling, req.stop_ids,\n"
        "                             *req.drafter, on_tokens, req.cancel,\n"
        "                             req.prompt_ids, req.sink);\n"
        "}"
    )
    return _unit(incs, ["memory", "span"], f, body)


def _vision_h(spec: ScaffoldSpec) -> str:
    body = """\
        class VisionEncoder {
          public:
            void encode(std::span<const PromptImage> images, Stream stream);
        };
    """
    return _unit(["seppia/engine.h", "seppia/types.h"], ["span"], spec.family, body, header=True)


def _vision_cpp(spec: ScaffoldSpec) -> str:
    body = """\
        void VisionEncoder::encode(std::span<const PromptImage>, Stream) {
        }
    """
    return _unit([f"models/{spec.family}/vision.h"], [], spec.family, body)


def _synthetic_h(spec: ScaffoldSpec) -> str:
    f = spec.family
    return (
        "#pragma once\n\n"
        '#include "synthetic/synthetic_api.h"\n\n'
        "namespace seppia::test::synthetic {\n\n"
        f"const SyntheticFamily& {f}_synthetic() noexcept;\n\n"
        "}  // namespace seppia::test::synthetic\n"
    )


def _synthetic_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    moe_lines = (
        "    g.experts = 4;\n"
        "    g.top_k = 2;\n"
        if spec.is_moe
        else "    g.experts = 0;\n"
             "    g.top_k = 0;\n"
    )
    return (
        f'#include "synthetic/{f}.h"\n\n'
        "namespace seppia::test::synthetic {\n"
        "namespace {\n\n"
        f"Geometry {f}_geometry() noexcept {{\n"
        "    Geometry g{};\n"
        "    g.hidden = 256;\n"
        "    g.vocab_size = 1024;\n"
        "    g.shortlist_size = 256;\n"
        "    g.num_layers = 2;\n"
        "    g.num_visits = 2;\n"
        "    g.q_heads = 4;\n"
        "    g.kv_heads = 2;\n"
        "    g.head_dim = 64;\n"
        "    g.inter_size = 256;\n"
        f"{moe_lines}"
        "    g.min_long_prompt_tokens = 512;\n"
        "    g.max_vram_bytes = 256ull * 1024ull * 1024ull;\n"
        "    return g;\n"
        "}\n\n"
        "}  // namespace\n\n"
        f"const SyntheticFamily& {f}_synthetic() noexcept {{\n"
        "    static constexpr SyntheticFamily k_family{\n"
        f"        .id = models::ArchFamily::{f},\n"
        f'        .name = "{f}",\n'
        "        .ready = false,\n"
        f"        .geometry = &{f}_geometry,\n"
        "        .write_checkpoint = nullptr,\n"
        "        .chat_samples = nullptr,\n"
        "        .max_observe_rows = 32,\n"
        "    };\n"
        "    return k_family;\n"
        "}\n\n"
        "}  // namespace seppia::test::synthetic\n"
    )


def plan_files(spec: ScaffoldSpec) -> dict[str, str]:
    f = spec.family
    base = f"src/models/{f}"
    files: dict[str, str] = {
        f"{base}/arch.h": _arch_h(spec),
        f"{base}/probe.h": _probe_h(spec),
        f"{base}/probe.cpp": _probe_cpp(spec),
        f"{base}/prompt.h": _prompt_h(spec),
        f"{base}/prompt.cpp": _prompt_cpp(spec),
        f"{base}/names.h": _names_h(spec),
        f"{base}/names.cpp": _names_cpp(spec),
        f"{base}/{f}.h": _family_h(spec),
        f"{base}/{f}.cpp": _family_cpp(spec),
        f"{base}/internal.h": _internal_h(spec),
        f"{base}/load.cpp": _load_cpp(spec),
        f"{base}/state.cpp": _state_cpp(spec),
    }
    if spec.multi_phase_forward:
        files[f"{base}/decode.cpp"] = _decode_cpp(spec)
        files[f"{base}/prefill.cpp"] = _prefill_cpp(spec)
    else:
        files[f"{base}/forward.cpp"] = _forward_cpp(spec)
    if spec.drafter == "mtp":
        files[f"{base}/mtp.h"] = _drafter_h(spec, "mtp")
        files[f"{base}/mtp/load.cpp"] = _drafter_load_cpp(spec, "mtp")
        files[f"{base}/mtp/forward.cpp"] = _drafter_forward_cpp(spec, "mtp")
        files[f"{base}/spec.cpp"] = _spec_cpp(spec)
    elif spec.drafter == "dspark":
        files[f"{base}/dspark.h"] = _drafter_h(spec, "dspark")
        files[f"{base}/dspark/load.cpp"] = _drafter_load_cpp(spec, "dspark")
        files[f"{base}/dspark/forward.cpp"] = _drafter_forward_cpp(spec, "dspark")
        files[f"{base}/spec.cpp"] = _spec_cpp(spec)
    elif spec.drafter == "dflash2":
        files[f"{base}/spec.cpp"] = _spec_cpp(spec)
    if spec.vision:
        files[f"{base}/vision.h"] = _vision_h(spec)
        files[f"{base}/vision.cpp"] = _vision_cpp(spec)
    files[f"tests/common/synthetic/{f}.h"] = _synthetic_h(spec)
    files[f"tests/common/synthetic/{f}.cpp"] = _synthetic_cpp(spec)
    return dict(sorted(files.items()))


def format_registration_snippets(spec: ScaffoldSpec) -> str:
    f = spec.family
    host_srcs = [
        f"     src/models/{f}/names.cpp",
        f"     src/models/{f}/probe.cpp",
        f"     src/models/{f}/prompt.cpp",
    ]
    cuda_srcs = [
        f"     src/models/{f}/{f}.cpp",
        f"     src/models/{f}/load.cpp",
        f"     src/models/{f}/state.cpp",
    ]
    if spec.multi_phase_forward:
        cuda_srcs.extend([f"     src/models/{f}/decode.cpp", f"     src/models/{f}/prefill.cpp"])
    else:
        cuda_srcs.append(f"     src/models/{f}/forward.cpp")
    if spec.drafter == "mtp":
        cuda_srcs.extend([
            f"     src/models/{f}/mtp/load.cpp",
            f"     src/models/{f}/mtp/forward.cpp",
            f"     src/models/{f}/spec.cpp",
        ])
    elif spec.drafter == "dspark":
        cuda_srcs.extend([
            f"     src/models/{f}/dspark/load.cpp",
            f"     src/models/{f}/dspark/forward.cpp",
            f"     src/models/{f}/spec.cpp",
        ])
    elif spec.drafter == "dflash2":
        cuda_srcs.append(f"     src/models/{f}/spec.cpp")
    if spec.vision:
        cuda_srcs.append(f"     src/models/{f}/vision.cpp")

    cuda_libs = [
        "     seppia_models_probe",
        "     seppia_models_common",
        "     seppia_spec",
        "     seppia_lora_fold",
        "     seppia_nn",
    ]
    if spec.vision:
        cuda_libs.append("     seppia_vision_prep")

    return "\n".join([
        "=== External Registration Snippets ===",
        "",
        "1) include/seppia/types.h (and include/seppia/model_config.h if adding a preset):",
        "   // Add any new public enum/option in include/seppia/types.h if needed.",
        f"   // Optional preset in include/seppia/model_config.h: static constexpr ModelConfig {f}_default() noexcept;",
        "",
        "2) src/models/common/model.h:",
        f"   enum class ArchFamily : uint8_t {{ ..., {f}, }};",
        f'   // k_arch_family_names: {{"{f}", ArchFamily::{f}}},',
        "",
        "3) CMakeLists.txt:",
        f"   # Add {f} to SEPPIA_RUNTIME_FAMILIES and append its probe/names/prompt TUs to seppia_models_probe.",
        "   # seppia_models_probe sources:",
        *host_srcs,
        "",
        f"   seppia_static_library(seppia_model_{f}",
        *cuda_srcs,
        "   )",
        f"   target_link_libraries(seppia_model_{f} PUBLIC",
        *cuda_libs,
        "   )",
        "",
        f"   # tests/common/synthetic/{f}.cpp is auto-discovered by family_cpu_contract & family_contract.",
        "",
        f"4) Golden logit fingerprints (tests/golden/logits/{f}/ & scripts/release_gate_gpu.py):",
        f"   # Generate independent oracle goldens into tests/golden/logits/{f}/<checkpoint_slug>.json",
        f"   # using scripts/gen_golden_logits.py and register '{f}' in FAMILY_MANIFEST_SLOTS.",
    ])


def scaffold(spec: ScaffoldSpec, root: Path, dry_run: bool = False) -> list[str]:
    files = plan_files(spec)
    fam_dir = root / "src" / "models" / spec.family
    existing = [rel for rel in files if (root / rel).exists()]
    if fam_dir.exists() or existing:
        conflict = existing[0] if existing else str(fam_dir.relative_to(root).as_posix())
        raise FileExistsError(f"target already exists: {conflict}")
    if not dry_run:
        for rel, content in files.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    return list(files.keys())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scaffold a canonical seppia model family under src/models/<family>/")
    ap.add_argument("family", help="Model family identifier (^[a-z][a-z0-9_]*$)")
    ap.add_argument("--arch", choices=("dense", "moe"), required=True, help="Transformer FFN architecture")
    ap.add_argument(
        "--drafter",
        choices=("mtp", "dflash2", "dspark", "none"),
        default="none",
        help="Optional speculative drafter layout (default: none)",
    )
    ap.add_argument("--vision", action="store_true", help="Include vision.{h,cpp} encoder skeleton")
    ap.add_argument(
        "--multi-phase-forward",
        action="store_true",
        help="Split forward.cpp into decode.cpp + prefill.cpp",
    )
    ap.add_argument("--root", default=str(ROOT), help="Repository root directory")
    ap.add_argument("--dry-run", action="store_true", help="Print planned files and snippets without writing")
    args = ap.parse_args(argv)

    err = validate_family_name(args.family)
    if err is not None:
        print(f"error: {err}", file=sys.stderr)
        return 2

    spec = ScaffoldSpec(
        family=args.family,
        arch=args.arch,
        drafter=args.drafter,
        vision=args.vision,
        multi_phase_forward=args.multi_phase_forward,
    )
    root = Path(args.root).resolve()
    try:
        created = scaffold(spec, root, dry_run=args.dry_run)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    action = "Planned" if args.dry_run else "Created"
    print(f"{action} {len(created)} files for family '{spec.family}' ({spec.arch}, drafter={spec.drafter}):")
    for rel in created:
        print(f"  {rel}")
    print()
    print(format_registration_snippets(spec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
