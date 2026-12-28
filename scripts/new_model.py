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
        "}"
    )
    return _unit(["seppia/model_config.h"], ["string_view"], spec.family, body, header=True)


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
        "mtp": "draft::Kind::mtp",
        "dspark": "draft::Kind::dspark",
        "dflash2": "draft::Kind::none",
        "none": "draft::Kind::none",
    }[spec.drafter]
    requires_mtp = "true" if spec.drafter in ("mtp", "dspark") else "false"
    drafter_mask_args = {
        "mtp": "draft::Kind::none, draft::Kind::mtp, draft::Kind::suffix, draft::Kind::hybrid",
        "dspark": "draft::Kind::none, draft::Kind::dspark, draft::Kind::suffix, draft::Kind::hybrid",
        "dflash2": "draft::Kind::none, draft::Kind::dflash2, draft::Kind::suffix, draft::Kind::hybrid",
        "none": "draft::Kind::none, draft::Kind::suffix",
    }[spec.drafter]
    vision_resident = "true" if spec.vision else "false"
    vision_probe_fn = (
        "vision_host::Layout probe_vision_layout(const checkpoint::Bundle&,\n"
        "                                        const FootprintProbeInput&) {\n"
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
        "                    BatchSpec{\n"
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


def _load_host_h(spec: ScaffoldSpec) -> str:
    body = """\
        struct MoeSpillPlan {
            bool is_spilled = false;
            int floor_slots = 0;
            std::vector<int> layer_vram_slots;
        };

        MoeSpillPlan resolve_spill_plan(const gpu::MemoryPlan& plan, const ArchParams& params);
    """
    return _unit([f"models/{spec.family}/arch.h", "mem/layout.h"], ["vector"], spec.family, body, header=True)


def _load_host_cpp(spec: ScaffoldSpec) -> str:
    body = """\
        MoeSpillPlan resolve_spill_plan(const gpu::MemoryPlan& plan, const ArchParams& params) {
            MoeSpillPlan out{};
            out.floor_slots = std::max(params.top_k, 1);
            out.is_spilled = plan.has_spilled_experts;
            out.layer_vram_slots.assign(
                static_cast<std::size_t>(std::max(params.num_layers, 0)),
                out.is_spilled ? out.floor_slots : params.experts);
            return out;
        }
    """
    return _unit([f"models/{spec.family}/load_host.h"], ["algorithm", "cstddef"], spec.family, body)


def _family_h(spec: ScaffoldSpec) -> str:
    return _unit([], [], spec.family, "void register_family();", header=True)


def _internal_h(spec: ScaffoldSpec) -> str:
    f = spec.family
    incs = [
        "cuda/arena.h",
        "cuda/stream.h",
        "models/common/batch.h",
        "models/common/head_policy.h",
        "models/common/kv_lifecycle.h",
        "models/common/model.h",
        "models/common/pruned_head.h",
        "models/common/step_graph.h",
        f"models/{f}/arch.h",
        f"models/{f}/probe.h",
        "nn/ctx.h",
        "nn/head.h",
        "nn/norm.h",
    ]
    if spec.is_moe:
        incs.extend(["models/common/spill_moe.h", f"models/{f}/load_host.h", "nn/moe.h"])
    else:
        incs.append("nn/mlp.h")
    if spec.drafter in ("mtp", "dspark"):
        incs.append(f"models/{f}/{spec.drafter}.h")
    if spec.has_spec:
        incs.extend(["models/common/spec/pending_commits.h", "models/common/spec/verify.h"])
    if spec.vision:
        incs.append(f"models/{f}/vision.h")
    incs.sort()

    block_ffn = "    nn::MoE moe{};\n    bool use_spill_moe = false;" if spec.is_moe else "    nn::Mlp mlp{};"
    state_extra: list[str] = []
    if spec.is_moe:
        state_extra.extend(["    MoeSpillPlan spill_plan{};", "    std::unique_ptr<SpillMoe> spill_moe;"])
    if spec.has_spec:
        state_extra.append("    spec::PendingCommits pending_commits{};")
    if spec.drafter == "dspark":
        state_extra.append("    std::unique_ptr<DsparkDrafter> dspark;")
    if spec.vision:
        state_extra.append("    std::unique_ptr<VisionEncoder> vision;")
    state_extra_block = ("\n" + "\n".join(state_extra)) if state_extra else ""

    spec_decl = (
        "\n    std::unique_ptr<draft::Drafter> make_native_drafter(\n"
        "        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;"
        if spec.has_spec
        else ""
    )
    run_spec_decl = (
        "    SpecStats run_spec_decode(\n"
        "        const float* first_logits_dev, int prompt_tokens, int max_new_tokens,\n"
        "        const Sampling& sampling, std::span<const int32_t> stop_ids,\n"
        "        draft::Drafter& drafter,\n"
        "        const std::function<bool(std::span<const int32_t>)>& on_tokens,\n"
        "        CancelToken cancel, std::span<const int32_t> prompt_tokens_vec = {},\n"
        "        const SpecRoundHook* hook = nullptr) override;\n"
        if spec.has_spec
        else "    SpecStats run_spec_decode(\n"
        "        const float*, int, int, const Sampling&, std::span<const int32_t>, draft::Drafter&,\n"
        "        const std::function<bool(std::span<const int32_t>)>&, CancelToken,\n"
        "        std::span<const int32_t> = {}, const SpecRoundHook* = nullptr) override {\n"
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
        "    model::PagedKv kv;\n"
        "    model::KvSlots slots{};\n"
        "    model::PrunedHead pruned_head{};\n"
        "    model::StepGraphCache<std::monostate, 64> step_graphs;\n"
        f"    int max_ctx_tokens = 0;{state_extra_block}\n"
        "};\n\n"
        "class Model final : public models::Model {\n"
        "  public:\n"
        "    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);\n"
        "    ~Model() override = default;\n\n"
        "    const ModelConfig& config() const noexcept override { return cfg_.model; }\n"
        "    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }\n"
        "    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }\n"
        "    Stream stream() const noexcept override { return stream_.get(); }\n"
        "    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }\n"
        "    const weights::Policy& resolved_policy() const noexcept override { return cfg_.policy; }\n"
        "    uint64_t model_hash() const noexcept override { return 0; }\n"
        "    std::string_view family_name() const noexcept override { return k_family_name; }\n"
        "    std::string_view default_model_id() const noexcept override { return k_family_name; }\n"
        "    FamilyCaps family_caps() const noexcept override { return family().caps; }\n"
        "    int vocab_size() const noexcept override { return cfg_.model.vocab_size; }\n"
        "    int max_ctx_tokens() const noexcept override { return state_.max_ctx_tokens; }\n"
        "    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override {\n"
        "        if (new_max_ctx_tokens > 0 && new_max_ctx_tokens < state_.max_ctx_tokens) {\n"
        "            state_.max_ctx_tokens = new_max_ctx_tokens;\n"
        "        }\n"
        "    }\n"
        "    kv::Format kv_format() const noexcept override { return cfg_.memory_plan.resolved_kv_format; }\n"
        f"    bool has_vision() const noexcept override {{ return {'state_.vision != nullptr' if spec.vision else 'false'}; }}\n"
        "    bool has_drafter() const noexcept override { return bound_drafter_ != nullptr; }\n"
        "    bool has_width(int m) const noexcept override { return m == 1; }\n"
        "    std::span<const int> verify_widths() const noexcept override { return {}; }\n"
        "    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }\n"
        "    void bind_drafter(draft::Drafter* drafter) override { bound_drafter_ = drafter; }\n"
        "    BatchSpec batch_spec() const noexcept override;\n"
        "    void init_batch_pool(const PoolConfig&) override {}\n"
        "    void warm_batch_graphs(std::span<const int> slot_buckets,\n"
        "                           std::span<const int> verify_row_buckets,\n"
        "                           std::size_t vram_floor_bytes = 0) override;\n"
        "    void reset_state() override { reset_slot(0); }\n"
        "    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}\n"
        "    void copy_slot(SlotRef, SlotRef) override {}\n"
        "    SlotSampleResult sample_slot_logits(int32_t, const SlotSampling&, const uint32_t* = nullptr,\n"
        "                                        int = 0) override {\n"
        "        return {};\n"
        "    }\n"
        "    BatchResult step_batch(const BatchRequest&) override { return {}; }\n"
        "    void prepare_transfer(Stream, std::optional<SlotRef>) override {}\n"
        "    bool describe_state_bundle(std::span<const int32_t>, std::optional<SlotRef>,\n"
        "                               StateBundle& out_bundle) const override {\n"
        "        out_bundle = StateBundle{};\n"
        "        return false;\n"
        "    }\n"
        "    void finalize_unpack(Stream, std::optional<SlotRef>) override {}\n"
        "    bool apply_slot_metadata(SlotRef, std::span<const int32_t> metadata) override {\n"
        "        return metadata.empty();\n"
        "    }\n"
        "    void set_inputs(std::span<const int32_t>, int) override {}\n"
        "    const float* run_step(int) override { return nullptr; }\n"
        "    const float* run_step_eager(int) override { return nullptr; }\n"
        "    void run_greedy_step1() override {}\n"
        f"{run_spec_decl}"
        "    void copy_logits_to_host(const float*, std::span<float>) const override {}\n"
        "    void clear_caches() override {\n"
        "        state_.step_graphs.clear(stream_.get());\n"
        "        if (bound_drafter_) bound_drafter_->clear_caches();\n"
        "    }\n"
        "    KvMemoryStats kv_memory_stats() const noexcept override {\n"
        "        return state_.kv.kv_memory_stats();\n"
        "    }\n\n"
        "    void load_weights();\n"
        "    void init_state();\n"
        "    void reset_slot(int32_t slot_id) override;\n"
        "    nn::LmHead make_lm_head() const noexcept;\n"
        "    void forward_step(nn::Ctx& c, int rows);\n"
        "    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;\n"
        f"    const float* decode_logits(int32_t token_id, int pos_tokens) override;{spec_decl}\n\n"
        "  private:\n"
        "    RuntimeConfig cfg_{};\n"
        "    weights::edit::Plan edit_plan_{};\n"
        "    cuda::OwnedStream stream_{};\n"
        "    draft::Drafter* bound_drafter_ = nullptr;\n"
        "    Weights weights_{};\n"
        "    State state_{};\n"
        "};"
    )
    return _unit(incs, ["cstddef", "cstdint", "functional", "memory", "span", "string_view", "variant", "vector"], f, body, header=True)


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
    incs = [f"models/{f}/internal.h", "models/common/loader.h"]
    if spec.is_moe:
        incs.append(f"models/{f}/load_host.h")
    incs.extend([f"models/{f}/names.h", "core/check.h"])
    moe_line = "\n    state_.spill_plan = resolve_spill_plan(cfg_.memory_plan, weights_.params);" if spec.is_moe else ""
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
    body = f"""\
        BatchSpec Model::batch_spec() const noexcept {{
            BatchSpec s{{}};
            s.max_slots = 1;
            s.max_neural_spec_slots =
                (bound_drafter_ != nullptr)
                    ? std::min(s.max_slots, bound_drafter_->slot_caps().max_neural_slots)
                    : 0;
            return s;
        }}

        void Model::init_state() {{
            SEPPIA_CHECK(cfg_.max_ctx_tokens > 0, "{f}: max_ctx_tokens must be positive");
            state_.max_ctx_tokens = cfg_.max_ctx_tokens;
            nn::Ctx mc = nn::Ctx::measure();
            forward_step(mc, 1);
            state_.scratch.resize(mc.total_bytes(), stream_.get());
        }}

        void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                                      std::span<const int> verify_row_buckets,
                                      std::size_t vram_floor_bytes) {{
            const model::WarmGraphPlan plan{{
                .graphs_enabled = cfg_.use_cuda_graphs,
                .pool_initialized = true,
                .max_slots = 1,
                .vram_floor_bytes = vram_floor_bytes,
                .seal_after_warm = true,
            }};
            model::warm_runtime_graphs(*this, state_.step_graphs, plan, slot_buckets,
                                       verify_row_buckets);
        }}

        void Model::reset_slot(int32_t slot_id) {{
            SEPPIA_CHECK(slot_id >= 0, "{f}: negative slot_id");
            state_.slots.clear_slot(slot_id);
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
        "PrefillResult Model::prefill(const PrefillRequest& req, draft::Drafter*) {\n"
        "    const int rows = static_cast<int>(req.tokens.size());\n"
        "    if (rows <= 0) return PrefillResult{};\n"
        "    nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());\n"
        "    forward_step(ctx, rows);\n"
        "    return PrefillResult{.last_logits_dev = nullptr, .processed_tokens = rows, .cancelled = false};\n"
        "}"
    )


def _decode_fn(f: str) -> str:
    return (
        "const float* Model::decode_logits(int32_t token_id, int pos_tokens) {\n"
        "    (void)token_id;\n"
        f'    SEPPIA_CHECK(pos_tokens >= 0, "{f}: negative decode position");\n'
        "    nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());\n"
        "    forward_step(ctx, 1);\n"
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
            "models/common/spec/mtp.h",
            "models/common/spec/suffix_hybrid.h",
            "nn/ctx.h",
            "seppia/draft.h",
        ]
        body = (
            "class Model;\n\n"
            "class MtpBackend {\n"
            "  public:\n"
            "    void load_weights(const std::filesystem::path& model_path);\n"
            "    void forward_step(nn::Ctx& c, int rows);\n"
            "    spec::MtpOps make_ops() noexcept;\n"
            "};\n\n"
            "std::unique_ptr<draft::Drafter> make_mtp_drafter(\n"
            "    Model& rt, const draft::Settings& settings, int max_ctx_tokens);\n"
            "std::unique_ptr<draft::Drafter> make_mtp_hybrid_drafter(\n"
            "    Model& rt, const draft::Settings& settings, int max_ctx_tokens);"
        )
        return _unit(incs, ["filesystem", "memory"], spec.family, body, header=True)

    body = (
        "class DsparkDrafter {\n"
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
            "    for (int m : spec::mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {\n"
            "        nn::Ctx mc = nn::Ctx::measure();\n"
            "        forward_step(mc, m);\n"
            "    }\n"
            "}"
        )
        return _unit([f"models/{f}/mtp.h", "core/check.h"], [], f, body)

    body = (
        "void DsparkDrafter::load_weights(const std::filesystem::path& drafter_path) {\n"
        f'    SEPPIA_CHECK(!drafter_path.empty(), "{f}: empty dspark drafter_path");\n'
        "}\n\n"
        "void DsparkDrafter::clear_caches() {\n"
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
            "spec::MtpOps MtpBackend::make_ops() noexcept {\n"
            "    spec::MtpOps ops{};\n"
            "    ops.self = this;\n"
            "    ops.destroy = [](void* self) noexcept { delete static_cast<MtpBackend*>(self); };\n"
            "    return ops;\n"
            "}\n\n"
            "std::unique_ptr<draft::Drafter> make_mtp_drafter(\n"
            "    Model& rt, const draft::Settings&, int max_ctx_tokens) {\n"
            "    auto backend = std::make_unique<MtpBackend>();\n"
            "    spec::MtpOps ops = backend->make_ops();\n"
            "    backend.release();\n"
            "    return std::make_unique<spec::MtpHost>(ops, max_ctx_tokens, rt.stream());\n"
            "}\n\n"
            "std::unique_ptr<draft::Drafter> make_mtp_hybrid_drafter(\n"
            "    Model& rt, const draft::Settings& settings, int max_ctx_tokens) {\n"
            "    constexpr spec::HybridConfig k_cfg{.use_cost_bypass = true};\n"
            "    auto backend = std::make_unique<MtpBackend>();\n"
            "    spec::MtpOps ops = backend->make_ops();\n"
            "    backend.release();\n"
            "    return std::make_unique<spec::SuffixHybridDrafter<spec::MtpHost>>(\n"
            f'        "{f} MTP+Suffix", "{f}_mtp_hybrid", k_cfg, settings, max_ctx_tokens, 0,\n'
            "        ops, max_ctx_tokens, rt.stream());\n"
            "}"
        )
        return _unit([f"models/{f}/internal.h", f"models/{f}/mtp.h", "core/check.h"], ["memory"], f, body)

    body = (
        "void DsparkDrafter::forward_step(nn::Ctx& c, int rows) {\n"
        f'    SEPPIA_CHECK(rows > 0, "{f}: dspark forward_step requires positive rows");\n'
        "    auto scope = c.scope();\n"
        "    (void)scope;\n"
        "}"
    )
    return _unit([f"models/{f}/dspark.h", "core/check.h"], [], f, body)


def _spec_cpp(spec: ScaffoldSpec) -> str:
    f = spec.family
    incs = [f"models/{f}/internal.h", "models/common/spec/verify.h"]
    if spec.drafter == "dflash2":
        incs.append("models/common/dflash2.h")
        init_body = "    (void)kind;\n    (void)settings;\n    (void)max_ctx_tokens;\n    return nullptr;"
    elif spec.drafter == "mtp":
        init_body = (
            "    if (kind == draft::Kind::hybrid) {\n"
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
            "        state_.dspark = std::make_unique<DsparkDrafter>();\n"
            "        state_.dspark->load_weights(cfg_.model_path);\n"
            "    }\n"
            "    return nullptr;"
        )
    body = (
        "std::unique_ptr<draft::Drafter> Model::make_native_drafter(\n"
        "    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {\n"
        f"{init_body}\n"
        "}\n\n"
        "SpecStats Model::run_spec_decode(\n"
        "    const float* first_logits_dev, int prompt_tokens, int max_new_tokens,\n"
        "    const Sampling& sampling, std::span<const int32_t> stop_ids,\n"
        "    draft::Drafter& drafter,\n"
        "    const std::function<bool(std::span<const int32_t>)>& on_tokens,\n"
        "    CancelToken cancel, std::span<const int32_t> prompt_tokens_vec,\n"
        "    const SpecRoundHook* hook) {\n"
        "    spec::Target target{};\n"
        "    target.self = this;\n"
        "    target.stream = stream_.get();\n"
        "    target.vocab_size = cfg_.model.vocab_size;\n"
        "    target.max_ctx_tokens = state_.max_ctx_tokens;\n"
        "    target.decode_single_logits = [](void* s, int32_t tok, int pos) -> const float* {\n"
        "        return static_cast<Model*>(s)->decode_logits(tok, pos);\n"
        "    };\n"
        "    return spec::Verify::run(target, first_logits_dev, prompt_tokens, max_new_tokens,\n"
        "                             sampling, stop_ids, drafter, on_tokens, cancel,\n"
        "                             prompt_tokens_vec, hook);\n"
        "}"
    )
    return _unit(incs, ["functional", "memory", "span"], f, body)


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
    if spec.is_moe:
        files[f"{base}/load_host.h"] = _load_host_h(spec)
        files[f"{base}/load_host.cpp"] = _load_host_cpp(spec)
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
    if spec.is_moe:
        host_srcs.insert(0, f"     src/models/{f}/load_host.cpp")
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
        f"     seppia_model_{f}_host",
        "     seppia_models_common",
        "     seppia_models_registry_host",
        "     seppia_lora",
        "     seppia_nn",
    ]
    if spec.vision:
        cuda_libs.append("     seppia_image")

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
        f"   # Add {f} to SEPPIA_RUNTIME_FAMILIES to auto-wire probes, factories, and tests/common/synthetic/{f}.cpp.",
        f"   seppia_static_library(seppia_model_{f}_host",
        *host_srcs,
        "   )",
        f"   target_link_libraries(seppia_model_{f}_host PUBLIC seppia_core seppia_mem_plan seppia_weights seppia_text)",
        f"   target_link_libraries(seppia_model_{f}_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)",
        "",
        f"   seppia_static_library(seppia_model_{f}",
        *cuda_srcs,
        "   )",
        f"   target_link_libraries(seppia_model_{f} PUBLIC",
        *cuda_libs,
        "   )",
        "",
        f"   # tests/common/synthetic/{f}.cpp is auto-discovered by family_host_contract & family_contract.",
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
