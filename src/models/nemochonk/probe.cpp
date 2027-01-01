#include "models/nemochonk/probe.h"

#include "core/checked.h"
#include "weights/io/checkpoint.h"
#include "core/os.h"
#include "core/json.h"
#include "kernels/dense/dense.h"
#include "spec/dflash2/config.h"
#include "weights/exl3.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "spec/plan/mtp.h"
#include "vision/probe.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::nemochonk {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("nemochonk") != std::string_view::npos;
}

bool has_object(const nlohmann::json& j, const char* key) noexcept {
    const auto it = j.find(key);
    return it != j.end() && it->is_object();
}

bool has_nonempty_string(const nlohmann::json& j, const char* key) noexcept {
    const auto it = j.find(key);
    return it != j.end() && it->is_string() && !it->get_ref<const std::string&>().empty();
}

bool matches_json(const JsonProbeView& view) noexcept {
    if (!view.text.is_object()) return false;
    if (has_nonempty_string(view.text, "hybrid_layer_pattern") && has_object(view.text, "gdp") &&
        has_object(view.text, "residual")) {
        const auto res = view.text.find("residual");
        if (has_object(*res, "wide_residual")) return true;
    }
    return false;
}

ModelConfig default_config() noexcept { return default_nano_model_config(); }

Sampling default_sampling() noexcept {
    Sampling s{};
    s.temperature = 1.0f;
    s.top_p = 1.0f;
    s.min_p = 0.005f;
    return s;
}

bool json_bool(const nlohmann::json& j, const char* key, bool fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_boolean()) return fallback;
    return it->get<bool>();
}

std::string json_str(const nlohmann::json& j, const char* key, std::string_view fallback) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return std::string(fallback);
    return it->get<std::string>();
}

RouterScore parse_router_bias_space(std::string_view s) {
    if (s == "score") return RouterScore::normalized_sigmoid_score_bias;
    if (s == "logit") return RouterScore::normalized_sigmoid_logit_bias;
    throw std::invalid_argument("nemochonk: invalid router_bias_space '" + std::string(s) + "'");
}

MtpNormMode parse_mtp_norm_strategy(std::string_view s) {
    if (s == "megatron") return MtpNormMode::megatron;
    if (s == "eagle") return MtpNormMode::eagle;
    throw std::invalid_argument("nemochonk: invalid mtp.norm_strategy '" + std::string(s) + "'");
}

constexpr std::array<std::string_view, 1> k_nemochonk_embed_stems = {
    "mm_embeddings.tok_embeddings",
};
constexpr std::array<std::string_view, 5> k_nemochonk_vision_prefixes = {
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_adapter.",
    "mm_embeddings.vision_language_projection.",
};

std::size_t mtp_weight_bytes(const weights::checkpoint::Bundle& bundle, int trunk_blocks,
                             const FootprintProbeInput& in) {
    using F = weights::QuantFormat;
    struct Matrix {
        weights::Dense weight{};
        std::size_t raw = 0;
    };
    const bool pack_body = in.profile.precision.draft != F::bf16;
    std::size_t total = 0;
    const auto charge = [&](weights::DensePlanes planes) {
        total = mem::sat_add(total, planes.reserved_bytes());
    };
    const auto charge_matrix = [&](const Matrix& m, bool can_pack) {
        const auto& w = m.weight;
        if (can_pack && pack_body) {
            if (const auto packed = mtp_body_pack(w, in.facts)) {
                charge(packed->planes);
                return;
            }
        }
        charge(mtp_native_planes(w, m.raw));
    };
    std::array<Matrix, 5> dsa{};
    for (const std::string_view name : bundle.names()) {
        if (!is_mtp_key(name, trunk_blocks) && !is_drafter_tensor_name(name)) continue;
        const auto& ti = bundle.require(name);
        if (is_moe_expert_tensor_name(name)) {
            if (!name.ends_with(".qscale_act")) charge({ti.bytes});
            continue;
        }
        if (name.ends_with(".qscale_weight") || name.ends_with(".qscale_act") ||
            is_host_scalar_scale_tensor(name, ti)) continue;
        const DenseTensor t(ti, DenseRole::dense);
        if (t.weight.rows == 0) {
            const bool vector = weights::effective_tensor_shape(ti).size() == 1 &&
                                weights::is_float_storage(ti.storage) &&
                                !name.ends_with(".suh") && !name.ends_with(".svh");
            const auto bytes = vector && ti.storage != weights::Storage::f32
                                   ? mem::sat_add(ti.bytes, ti.bytes)
                                   : ti.bytes;
            charge({bytes});
            continue;
        }
        Matrix m{t.weight, ti.bytes};
        if (name.ends_with(".indexer.attn_k.weight") || name.ends_with(".indexer.wk.weight")) {
            dsa[3] = m;
        } else if (name.ends_with(".indexer.proj.weight") ||
                   name.ends_with(".indexer.weights_proj.weight")) {
            dsa[4] = m;
        } else if (name.ends_with(".attn_q.weight") || name.ends_with(".attention.wq.weight")) {
            dsa[0] = m;
        } else if (name.ends_with(".attn_k.weight") || name.ends_with(".attention.wk.weight")) {
            dsa[1] = m;
        } else if (name.ends_with(".attn_v.weight") || name.ends_with(".attention.wv.weight")) {
            dsa[2] = m;
        } else {
            const bool keep = name.ends_with(".ffn_gate_inp.weight") || name.ends_with(".gate.weight") ||
                              name.ends_with(".indexer.attn_q_b.weight") ||
                              name.ends_with(".indexer.wq_b.weight");
            charge_matrix(m, !keep);
        }
    }
    for (std::size_t i = 0; i < dsa.size();) {
        auto run = dsa[i++];
        if (!run.weight.rows) continue;
        while (i < dsa.size() && dsa[i].weight.cols == run.weight.cols &&
               dsa[i].weight.format == run.weight.format) {
            run.weight.rows = weights::add_matrix_rows(run.weight.rows, dsa[i].weight.rows);
            run.raw = mem::sat_add(run.raw, dsa[i].raw);
            ++i;
        }
        charge_matrix(run, true);
    }
    return total;
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const ArchConfig arch = parse_arch_json(view);
    cfg = arch.base;
}

void parse_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const ArchConfig arch = parse_arch_gguf(file, pfx);
    cfg = arch.base;
}

mem::ModelFootprint probe_nemochonk_footprint(const FootprintProbeInput& in) {
    ArchConfig arch{};
    if (!in.model_path.empty()) {
        arch = load_arch_config(in.model_path);
    } else {
        arch.base = in.config.hidden > 0 ? in.config : default_config();
        arch.schedule = parse_hybrid_pattern(k_nano_pattern);
        arch.base.num_layers = arch.schedule.num_blocks();
        arch.base.num_visits = arch.schedule.num_blocks();
        arch.base.full_visits = arch.schedule.num_dsa;
        arch.base.sliding_visits = 0;
        arch.mtp.enabled = arch.base.has_mtp;
    }

    const ModelConfig& cfg = arch.base;
    const bool has_block_scaled =
        in.facts.cc_major > 0
            ? in.facts.has_block_scaled_mma
            : (in.profile.precision.dense == weights::QuantFormat::mxfp8);

    FootprintProbeInput probe_in = in;
    probe_in.config = cfg;
    auto select = [&](DenseTensor& tensor, const FootprintProbeInput& input,
                      const weights::checkpoint::Bundle& bundle) -> weights::DensePlanes {
        using F = weights::QuantFormat;
        const auto& src = tensor.src;
        const bool gguf = src.source_container == weights::Container::gguf;
        if (src.name.ends_with(".qscale_weight")) return {};
        const auto key = gguf ? std::nullopt : map_safetensors_key(src.name, arch.schedule);
        const std::string_view canonical = key ? key->canonical : src.name;
        if (f32_vector(canonical) || canonical.ends_with(".ssm_a.weight") ||
            canonical.ends_with(".exp_probs_b.bias")) {
            return weights::vector_planes<float>(src.numel());
        }
        if (gguf) return tensor.encoded(false, true);
        if (canonical.ends_with("_conv1d.weight")) {
            constexpr std::string_view suffix = "q_conv1d.weight";
            const auto prefix = src.name.substr(0, src.name.size() - suffix.size());
            const auto* q = bundle.find(prefix + std::string(suffix));
            const auto* k = bundle.find(prefix + "k_conv1d.weight");
            const auto* v = bundle.find(prefix + "v_conv1d.weight");
            if (q && k && v) {
                if (&src != q) return {};
                const auto n = mem::sat_add(q->numel(), mem::sat_add(k->numel(), v->numel()));
                return weights::vector_planes<float>(n);
            }
            return weights::vector_planes<float>(src.numel());
        }
        if (!tensor.floating() || tensor.role == DenseRole::embed ||
            (tensor.weight.cols % 32) != 0) {
            return tensor.encoded();
        }
        const auto fmt = input.profile.precision.dense;
        const bool gdp = key && key->block_idx >= 0 &&
            arch.schedule.blocks[static_cast<std::size_t>(key->block_idx)].mixer == MixerKind::gdp &&
            src.name.find(".attention.") != std::string::npos;
        const auto rows = tensor.weight.rows;
        const auto cols = tensor.weight.cols;
        if (gdp && (fmt == F::q8_0 || fmt == F::q6_k)) {
            tensor.weight.format = F::q8_0;
            return weights::split_q8_planes(rows, cols);
        }
        if (!has_block_scaled || (fmt != F::mxfp8 && fmt != F::fp8)) return tensor.encoded();
        const bool online = fmt == F::mxfp8 && (gdp || tensor.role == DenseRole::head);
        if (!online) {
            if (!key || !bundle.contains(std::string(strip_tensor_weight_suffix(src.name)) +
                                           ".qscale_weight")) return tensor.encoded();
            const auto stem = strip_tensor_weight_suffix(src.name);
            const auto prefix = std::string(stem.substr(0, stem.rfind('.') + 1));
            const bool missing_gates = gdp && (!bundle.contains(prefix + "wo_gate.qscale_weight") ||
                !bundle.contains(prefix + "w_decay.qscale_weight") ||
                !bundle.contains(prefix + "w_beta.qscale_weight"));
            const auto& name = key->canonical;
            const bool reordered = gdp && (name.ends_with(".attn_k.weight") ||
                name.ends_with(".attn_v.weight") || name.ends_with(".ssm_beta.weight"));
            if (reordered || is_bf16_excluded_from_mxfp8(name, gdp, missing_gates)) {
                return tensor.encoded();
            }
        }
        tensor.weight.format = F::mxfp8;
        return weights::mxfp8_planes(rows, cols, true);
    };

    const TensorNamingSchema schema{
        .embed_stems = k_nemochonk_embed_stems,
        .vision_prefixes = k_nemochonk_vision_prefixes,
        .safetensors_sublayer_to_layer = arch.schedule.sublayer_to_block,
    };

    const bool wants_mtp_weights =
        in.has_drafter && in.profile.drafter != spec::Kind::none &&
        in.profile.drafter != spec::Kind::suffix && in.profile.drafter != spec::Kind::dflash2;
    if (wants_mtp_weights) {
        probe_in.drafter_path.reset();
        probe_in.profile.drafter = spec::Kind::none;
    }
    weights::checkpoint::Bundle bundle;
    const auto adapters = [&](const weights::checkpoint::Bundle&) {
        return open_adapters(arch, probe_in.loras);
    };
    mem::ModelFootprint fp = probe_standard_footprint(
        probe_in, schema, &bundle, select, {.host_embed = HostEmbedMode::always_bf16}, adapters);
    const bool has_bundle = !in.model_path.empty() && bundle.size() > 0;
    const bool bundle_is_safetensors = has_bundle && bundle.gguf() == nullptr;
    fp.supports_nvme_experts = false;

    bool has_mtp = false;
    std::optional<MtpSource> mtp;
    if (wants_mtp_weights) {
        mtp.emplace(bundle, in.drafter_path);
        if (!mtp->embedded() || has_bundle) {
            const auto& source = mtp->bundle();
            const auto bytes = mtp_weight_bytes(source, arch.schedule.num_blocks(), in);
            fp.drafter.storage = mem::WorkingSet{bytes};
            has_mtp = mtp_projection_stem(source, arch.schedule.num_blocks()).has_value();
            if (has_mtp) fp.drafter.native = spec::Kind::mtp;
        } else if (in.model_path.empty()) {
            has_mtp = arch.mtp.enabled;
        }
    }

    if (cfg.hidden > 0 && (cfg.hidden % 256) == 0 && cfg.vocab_size > 0) {
        const std::size_t q6_head_bytes = math::align_up(
            static_cast<std::size_t>(cfg.vocab_size) * static_cast<std::size_t>(cfg.hidden / 256) *
                std::size_t{210},
            std::size_t{256});
        if (fp.lm_head_bytes > q6_head_bytes) {
            fp.lm_head_q6_bytes = q6_head_bytes;
        }
    }

    const std::size_t dsa_layers = static_cast<std::size_t>(arch.schedule.num_dsa);
    if (arch.schedule.num_dsa > 0) {
        const int idx_ratio =
            cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
        const int budget = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_idx_topk;
        fp.kv_resident = mem::KvResidentCapability{
            .supported = true,
            .sparse_block_tokens = idx_ratio,
            .max_selected_blocks_per_row = std::max(1, budget / std::max(1, idx_ratio)),
            .min_resident_pages = 1024,
        };
    }

    const std::size_t gdp_bytes = gdp_state_bytes(arch.schedule.num_gdp, cfg.gdn_k_heads,
                                                  cfg.gdn_head_dim, arch.gdp_v_head_dim,
                                                  cfg.gdn_conv_k, arch.num_householder);
    const int tap_count = fp.drafter.tap_count > 0 ? fp.drafter.tap_count : (has_mtp ? 6 : 0);
    const std::size_t taps_verify_row_bytes =
        (tap_count > 0 && cfg.hidden > 0)
            ? static_cast<std::size_t>(tap_count) * static_cast<std::size_t>(cfg.hidden) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t family_verify_row_bytes =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float) +
        taps_verify_row_bytes;

    finalize_family_footprint(
        fp,
        FamilyFootprintSpec{
            .kv_layout = KvLayoutKind::gqa_qsa,
            .supported_kv_mask = k_gqa_kv_mask,
            .prefer_default_kv = true,
            .full_layers = static_cast<int>(dsa_layers),
            .page_tokens = seppia::kernels::attn::k_kv_page_tokens,
            .extra_kv_bytes_per_page =
                single_layer_kv_bytes(kv::Format::bf16, seppia::kernels::attn::k_kv_page_tokens, cfg).pool,
            .base_slot_state_bytes = gdp_bytes,
            .family_checkpoint_bytes = gdp_bytes,
            .family_has_checkpoints = true,
            .family_verify_row_bytes = family_verify_row_bytes,
            .vmm_grow_chunk_bytes = std::size_t{2} << 20,
            .min_prefill_chunk_tokens = std::min(fp.max_prefill_chunk_tokens, 4096),
            .min_verify_rows = in.has_drafter ? k_max_decode_m : 0,
        },
        probe_in);

    const kv::Format probe_kv_fmt = kv::is_supported_format(in.profile.precision.kv)
                                        ? in.profile.precision.kv
                                        : fp.default_kv_format;
    const seppia::kernels::attn::GqaShape dsa_shape{
        .q_heads = std::max(1, cfg.q_heads),
        .kv_heads = std::max(1, cfg.kv_heads),
        .head_dim = std::max(1, cfg.head_dim),
    };
    const auto dsa_split_k_bytes = [&](int max_rows) noexcept -> std::size_t {
        if (arch.schedule.num_dsa <= 0 || max_rows <= 0) return 0;
        const int splits = seppia::kernels::attn::plan_gqa_decode_splits(
            dsa_shape.kv_heads, max_rows, in.facts.sms);
        return seppia::kernels::attn::gqa_decode_partials_bytes(max_rows, dsa_shape, splits);
    };
    const int planned_ctx = (in.profile.ctx.tokens > 0)
                                ? std::max(64, in.profile.ctx.tokens)
                                : std::max(64, cfg.max_position_embeddings);
    std::size_t mtp_runtime_bytes = 0;
    if (has_mtp) {
        const int page_toks = seppia::kernels::attn::k_kv_page_tokens;
        const kv::Format mtp_kv_fmt = resolve_mtp_kv_format(probe_kv_fmt, in.facts.has_fp8);
        const KvLayerBytes mtp_page = single_layer_kv_bytes(mtp_kv_fmt, page_toks, cfg);
        const std::size_t mtp_page_bytes = mtp_page.k + mtp_page.v + mtp_page.aux + mtp_page.pool;
        const std::size_t hidden_u = static_cast<std::size_t>(std::max(1, cfg.hidden));
        const std::size_t pending_h_bytes = hidden_u * sizeof(uint16_t);
        const int mtp_fitted_ctx = planned_ctx;
        const std::size_t eff_vram_bytes =
            in.vram_budget_bytes ? std::min(in.facts.vram_bytes, *in.vram_budget_bytes)
                                 : in.facts.vram_bytes;
        const spec::MtpFootprintPlan mtp_plan = spec::plan_mtp_footprint(spec::MtpFootprintSpec{
            .fitted_ctx_tokens = mtp_fitted_ctx,
            .min_ctx_tokens = 64,
            .page_tokens = page_toks,
            .bytes_per_page = mtp_page_bytes,
            .fixed_extra_slot_bytes = pending_h_bytes,
            .page_table_entry_bytes = sizeof(int32_t),
            .requested_slots = spec::k_mtp_max_neural_slots,
            .usable_vram_bytes = eff_vram_bytes / 4u,
            .total_vram_bytes = eff_vram_bytes,
        });
        fp.drafter.max_neural_slots = mtp_plan.max_neural_slots;
        fp.drafter.neural_slot_bytes = mtp_plan.slot0_bytes;
        fp.drafter.neural_extra_budget_bytes = mtp_plan.ring.extra_vram_budget_bytes;
        fp.drafter.neural_slot_min_bytes = mtp_plan.extra_slot_bytes;
        const std::size_t mtp_io_bytes =
            math::align_up(static_cast<std::size_t>(spec::k_suffix_max_tokens) * sizeof(int32_t),
                           weights::k_align_bytes) +
            math::align_up(static_cast<std::size_t>(spec::k_mtp_max_batch_slots) * hidden_u *
                               sizeof(uint16_t),
                           weights::k_align_bytes) +
            math::align_up(static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float),
                           weights::k_align_bytes) +
            weights::k_align_bytes;
        const std::size_t mtp_split_k = std::max(
            dsa_split_k_bytes(spec::k_mtp_max_batch_slots),
            dsa_split_k_bytes(spec::k_mtp_max_batch_observe_rows));
        const std::size_t mtp_scratch_bytes = mem::sat_add(
            math::align_up(static_cast<std::size_t>(spec::k_mtp_max_batch_observe_rows) *
                               hidden_u * 8u * sizeof(uint16_t),
                           weights::k_align_bytes),
            mtp_split_k);
        mtp_runtime_bytes =
            mem::sat_add(mtp_plan.slot0_bytes, mem::sat_add(mtp_io_bytes, mtp_scratch_bytes));
    }
    const std::size_t decode_split_k =
        std::max(dsa_split_k_bytes(k_max_wide_verify_m), dsa_split_k_bytes(k_max_step_rows));
    fp.decode_scratch_bytes = mem::sat_add(
        fp.decode_scratch_bytes,
        mem::sat_add(seppia::kernels::dense::q8_workspace_bytes(),
                     mem::sat_add(decode_split_k, mtp_runtime_bytes)));
    const std::size_t prefill_taps_bytes =
        (tap_count > 0 && cfg.hidden > 0)
            ? static_cast<std::size_t>(std::clamp(in.profile.prefill_chunk_tokens, 64, 512)) *
                  static_cast<std::size_t>(tap_count) * static_cast<std::size_t>(cfg.hidden) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t full_prefill_bytes =
        mem::sat_add(fp.prefill.preferred_bytes, prefill_taps_bytes);
    const std::size_t unstaged_prefill_bytes = estimate_unstaged_prefill_bytes(
        arch, tap_count, moe::k_spill_max_decode_rows, planned_ctx);
    const std::size_t min_prefill_bytes = std::min(unstaged_prefill_bytes, full_prefill_bytes);
    fp.prefill = {min_prefill_bytes, std::max(min_prefill_bytes, full_prefill_bytes)};

    if (!in.model_path.empty() && cfg.experts > 0) {
        const auto elements = checked::mul(arch.moe_inter_size, arch.moe_latent_dim);
        const auto stride = checked::mul(checked::ceil_div(elements, 32), 17);
        std::array<std::size_t, 6> planes{stride, 0, 0, stride};
        auto slab = checked::add(stride, stride);
        bool is_exl3 = false;
        bool exl3_cpu_miss_ok = false;
        bool has_mxfp4_scales = false;
        if (bundle_is_safetensors) {
            for (std::string_view nm : bundle.names()) {
                if (!is_exl3 && nm.find(".experts.0.w1.trellis") != std::string_view::npos) {
                    is_exl3 = true;
                    if (const auto* ti = bundle.find(nm); ti != nullptr) {
                        const int bits = weights::parse_exl3_trellis_bits(
                            *ti, arch.moe_inter_size, arch.moe_latent_dim, "probe");
                        const std::size_t e1 = weights::exl3_trellis_bytes(
                            arch.moe_inter_size, arch.moe_latent_dim, bits);
                        const std::size_t e2 = weights::exl3_trellis_bytes(
                            arch.moe_latent_dim, arch.moe_inter_size, bits);
                        const std::size_t w1_suh =
                            static_cast<std::size_t>(arch.moe_latent_dim) * sizeof(uint16_t);
                        const std::size_t w1_svh =
                            static_cast<std::size_t>(arch.moe_inter_size) * sizeof(uint16_t);
                        const std::size_t w2_suh = w1_svh;
                        const std::size_t w2_svh = w1_suh;
                        planes = {e1, w1_suh, w1_svh, e2, w2_suh, w2_svh};
                        slab = checked::add(checked::add(e1, e2),
                                            checked::add(checked::add(w1_suh, w1_svh),
                                                         checked::add(w2_suh, w2_svh)));
                        const std::string_view stem =
                            nm.substr(0, nm.size() - std::string_view(".trellis").size());
                        const uint8_t cb =
                            bundle.contains(std::string(stem) + ".mcg")
                                ? static_cast<uint8_t>(weights::Exl3Codebook::mcg)
                                : uint8_t{0};
                        const uint8_t req_flags = static_cast<uint8_t>(
                            weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh);
                        exl3_cpu_miss_ok = moe::supports_cpu_miss_compute_layer(
                            weights::QuantFormat::exl3, weights::ExpertLayout::row_major,
                            weights::QuantFormat::exl3, weights::ExpertLayout::row_major,
                            weights::GateUpLayout::nongated, arch.moe_latent_dim,
                            arch.moe_inter_size, static_cast<uint8_t>(bits),
                            static_cast<uint8_t>(bits), cb, req_flags, true);
                    }
                }
                if (nm.find(".experts.0.w1.weight_scale") != std::string_view::npos) {
                    has_mxfp4_scales = true;
                }
            }
        }
        const std::size_t expected_moe = static_cast<std::size_t>(arch.schedule.num_moe);
        if (fp.moe_layers.empty() ||
            (bundle_is_safetensors && fp.moe_layers.size() != expected_moe)) {
            fp.moe_layers.clear();
            for (int b = 0; b < arch.schedule.num_blocks(); ++b) {
                if (arch.schedule.blocks[static_cast<std::size_t>(b)].ffn != FfnKind::moe) continue;
                fp.moe_layers.push_back(mem::LayerExpertFootprint{
                    .layer = b,
                    .experts = cfg.experts,
                    .top_k = cfg.top_k,
                    .expert_slab_bytes = slab,
                    .size_class_id = 0,
                    .plane_strides = planes,
                    .resident_only = false,
                });
            }
        }
        if (bundle_is_safetensors && !fp.moe_layers.empty()) {
            for (auto& layer : fp.moe_layers) {
                if (!is_exl3 && !has_mxfp4_scales) continue;
                layer.expert_slab_bytes = slab;
                layer.plane_strides = planes;
                layer.resident_only = false;
            }
            fp.supports_cpu_miss_compute = (is_exl3 && exl3_cpu_miss_ok) || has_mxfp4_scales;
        }
        const bool is_single_plane_gguf =
            !bundle_is_safetensors && !fp.moe_layers.empty() &&
            fp.moe_layers[0].plane_strides[1] == 0u && fp.moe_layers[0].plane_strides[4] == 0u;
        fp.supports_mmap_experts =
            fp.supports_cpu_miss_compute &&
            (bundle_is_safetensors ? (!is_exl3 && has_mxfp4_scales) : is_single_plane_gguf);
        fp.measure_hybrid_stage_bytes =
            fp.supports_cpu_miss_compute ? moe::measure_spill_hybrid_stage_bytes : nullptr;

        if (fp.moe_layers.size() == k_moe_miss_weights.size()) {
            for (std::size_t mi = 0; mi < fp.moe_layers.size(); ++mi) {
                fp.moe_layers[mi].slot_weight = k_moe_miss_weights[mi];
            }
        }

        const MtpMxfp4Layout mtp_mxfp4 =
            (has_mtp && arch.mtp.is_moe && !fp.moe_layers.empty() && fp.supports_cpu_miss_compute)
                ? mtp->tierable_mxfp4(arch.schedule.num_blocks())
                : MtpMxfp4Layout{};
        if (mtp_mxfp4.expert_file_bytes > 0) {
            const std::size_t mtp_exp_bytes = mtp_mxfp4.expert_file_bytes;
            const auto mtp_stride = [&](std::size_t bytes) {
                if (!bytes) return stride;
                if (bytes % cfg.experts) throw std::invalid_argument("incomplete MTP expert plane");
                return bytes / cfg.experts;
            };
            const auto w1 = mtp_stride(mtp_mxfp4.packed_planes[0]);
            const auto w2 = mtp_stride(mtp_mxfp4.packed_planes[1]);
            fp.drafter.storage = mem::WorkingSet{
                mem::sat_sub(fp.drafter.storage.minimum_bytes, mtp_exp_bytes)};
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = arch.schedule.num_blocks(),
                .experts = cfg.experts,
                .top_k = cfg.top_k,
                .expert_slab_bytes = checked::add(w1, w2),
                .size_class_id = 0,
                .slot_weight = k_mtp_moe_slot_weight,
                .plane_strides = {w1, 0, 0, w2},
            });
        }
    }

    const bool has_taps = in.has_drafter && fp.drafter.tap_count > 0;
    const bool has_sparse_dsa =
        cfg.indexer_budget > 0 &&
        (in.profile.ctx.tokens <= 0 || in.profile.ctx.tokens > cfg.indexer_budget);
    const int mtp_warm_plans =
        (has_mtp && has_sparse_dsa)
            ? dsa_mtp_warm_plan_count(planned_ctx, cfg.indexer_budget)
            : 1;
    fp.warm_graphs = warm_graph_profile({
        .has_drafter = in.has_drafter,
        .record_taps = has_taps,
        .has_sparse_attn = has_sparse_dsa,
        .drafter_warm_plans = mtp_warm_plans,
    });
    return fp;
}

}  // namespace

ArchConfig parse_arch_json(const JsonProbeView& view) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    ArchConfig arch{};
    arch.base = default_nano_model_config();

    ModelConfig& cfg = arch.base;
    cfg.hidden = json_int(text, "dim", json_int(text, "hidden_size", cfg.hidden));
    cfg.vocab_size = json_int(text, "vocab_size", cfg.vocab_size);
    cfg.vocab_padded = cfg.vocab_size;
    cfg.q_heads = json_int(text, "n_heads", json_int(text, "num_attention_heads", cfg.q_heads));
    cfg.kv_heads = json_int(text, "n_kv_heads", json_int(text, "num_key_value_heads", cfg.kv_heads));
    cfg.head_dim = json_int(text, "head_dim", cfg.head_dim);
    cfg.rms_norm_eps = json_float(text, "norm_eps", json_float(text, "rms_norm_eps", cfg.rms_norm_eps));
    cfg.max_position_embeddings =
        json_int(text, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.rope_theta = json_float(text, "rope_theta", cfg.rope_theta);
    cfg.rope_kind = RopeKind::none;
    cfg.rotary_dim = 0;

    arch.dense_inter_size = json_int(text, "hidden_dim", json_int(text, "intermediate_size", k_dense_inter));
    arch.act_clamp = json_float(text, "squared_relu_tanh_clamp_scale", k_act_clamp);

    if (const auto it = text.find("softmax_tanh_gating"); it != text.end() && !it->is_null()) {
        if (!it->is_number()) {
            throw std::invalid_argument("nemochonk: softmax_tanh_gating must be number or null");
        }
        const float cap = it->get<float>();
        if (!std::isfinite(cap) || cap <= 0.0f) {
            throw std::invalid_argument("nemochonk: softmax_tanh_gating must be finite and > 0");
        }
        arch.softmax_tanh_gating = cap;
    }

    const std::string pat = json_str(text, "hybrid_layer_pattern", k_nano_pattern);
    const int n_sublayers = json_int(text, "n_layers", static_cast<int>(pat.size()));
    if (static_cast<int>(pat.size()) != n_sublayers) {
        throw std::invalid_argument(
            "nemochonk: hybrid_layer_pattern length does not match n_layers");
    }
    arch.schedule = parse_hybrid_pattern(pat);
    cfg.num_layers = arch.schedule.num_blocks();
    cfg.num_visits = arch.schedule.num_blocks();
    cfg.full_visits = arch.schedule.num_dsa;
    cfg.sliding_visits = 0;

    if (const auto res = text.find("residual"); res != text.end() && res->is_object()) {
        if (const auto wr = res->find("wide_residual"); wr != res->end() && wr->is_object()) {
            cfg.hc_count = json_int(*wr, "num_residuals", cfg.hc_count);
            if (const auto ret = wr->find("retention"); ret != wr->end() && ret->is_object()) {
                arch.wide_max_forget = json_float(*ret, "max_forget", arch.wide_max_forget);
            }
        }
    }

    if (const auto gdp = text.find("gdp"); gdp != text.end() && gdp->is_object()) {
        cfg.gdn_k_heads = json_int(*gdp, "n_qk_heads", cfg.gdn_k_heads);
        cfg.gdn_v_heads = json_int(*gdp, "n_v_heads", cfg.gdn_k_heads);
        cfg.gdn_head_dim = json_int(*gdp, "qk_head_dim", cfg.gdn_head_dim);
        arch.gdp_v_head_dim = json_int(*gdp, "v_head_dim", arch.gdp_v_head_dim);
        cfg.gdn_conv_k = json_int(*gdp, "conv_kernel_size", cfg.gdn_conv_k);
        arch.num_householder = json_int(*gdp, "num_householder", arch.num_householder);
        if (const auto dec = gdp->find("decay"); dec != gdp->end() && dec->is_object()) {
            if (const auto lb = dec->find("lower_bound"); lb != dec->end() && !lb->is_null()) {
                if (!lb->is_number()) {
                    throw std::invalid_argument("nemochonk: gdp.decay.lower_bound must be number");
                }
                arch.gdp_decay_min = lb->get<float>();
            }
        }
    }

    if (const auto dsa = text.find("dsa"); dsa != text.end() && dsa->is_object()) {
        cfg.indexer_q_heads = json_int(*dsa, "n_heads", cfg.indexer_q_heads);
        cfg.indexer_kv_heads = 1;
        cfg.indexer_head_dim = json_int(*dsa, "head_dim", cfg.indexer_head_dim);
        cfg.indexer_budget = json_int(*dsa, "topk", cfg.indexer_budget);
        cfg.indexer_compress_ratio = 1;
        arch.indexer_norm_eps = json_float(*dsa, "norm_eps", arch.indexer_norm_eps);
        arch.fp8_kv_cache = json_bool(*dsa, "fp8_kv_cache", true);
    }

    if (const auto moe = text.find("moe"); moe != text.end() && moe->is_object()) {
        cfg.experts = json_int(*moe, "num_experts", cfg.experts);
        cfg.top_k = json_int(*moe, "num_experts_per_tok", cfg.top_k);
        arch.num_shared_experts = json_int(*moe, "num_shared_experts", arch.num_shared_experts);
        arch.moe_inter_size = json_int(*moe, "expert_hidden_dim", arch.moe_inter_size);
        arch.moe_latent_dim = json_int(*moe, "expert_latent_dim", arch.moe_latent_dim);
        cfg.inter_size = arch.moe_inter_size;
        cfg.shared_inter_size = arch.moe_inter_size;
        cfg.routed_scaling_factor = json_float(*moe, "routed_scale", cfg.routed_scaling_factor);
        arch.shortcut_moe_pos1 = json_bool(*moe, "shortcut_moe_pos1", true);
        const std::string renorm = json_str(*moe, "renorm_strategy", "NORMALIZED_SIGMOID");
        if (renorm != "NORMALIZED_SIGMOID") {
            throw std::invalid_argument("nemochonk: unsupported moe.renorm_strategy '" + renorm + "'");
        }
        arch.expert_weights_norm = true;
        const std::string bspace = json_str(*moe, "router_bias_space", "score");
        cfg.router_score = parse_router_bias_space(bspace);
    }

    if (const auto mtp = text.find("mtp"); mtp != text.end() && mtp->is_object()) {
        arch.mtp.enabled = true;
        cfg.has_mtp = true;
        arch.mtp.n_layers = json_int(*mtp, "n_layers", 1);
        arch.mtp.depth = json_int(*mtp, "depth", k_mtp_default_depth);
        cfg.max_mtp_depth = std::max(arch.mtp.depth, 6);
        arch.mtp.is_moe = json_bool(*mtp, "is_moe", true);
        arch.mtp.shortcut_moe = json_bool(*mtp, "shortcut_moe", true);
        arch.mtp.norm_strategy = parse_mtp_norm_strategy(json_str(*mtp, "norm_strategy", "megatron"));
        arch.mtp.index_share_for_mtp_iteration =
            json_bool(*mtp, "index_share_for_mtp_iteration", false);
        arch.mtp.fp8_kv_cache = arch.fp8_kv_cache;
        arch.mtp.dsa_heads = cfg.indexer_q_heads;
        arch.mtp.dsa_head_dim = cfg.indexer_head_dim;
        arch.mtp.dsa_topk = cfg.indexer_budget;
        arch.mtp.dsa_norm_eps = arch.indexer_norm_eps;
        if (const auto mdsa = mtp->find("dsa"); mdsa != mtp->end() && mdsa->is_object()) {
            arch.mtp.dsa_heads = json_int(*mdsa, "n_heads", arch.mtp.dsa_heads);
            arch.mtp.dsa_head_dim = json_int(*mdsa, "head_dim", arch.mtp.dsa_head_dim);
            arch.mtp.dsa_topk = json_int(*mdsa, "topk", arch.mtp.dsa_topk);
            arch.mtp.dsa_norm_eps = json_float(*mdsa, "norm_eps", arch.mtp.dsa_norm_eps);
            arch.mtp.fp8_kv_cache = json_bool(*mdsa, "fp8_kv_cache", arch.fp8_kv_cache);
        }
    } else {
        arch.mtp.enabled = false;
        cfg.has_mtp = false;
        cfg.max_mtp_depth = 0;
    }

    const nlohmann::json* vis = nullptr;
    if (const auto it = root.find("vision_encoder"); it != root.end() && it->is_object()) {
        vis = &(*it);
    } else if (const auto it2 = root.find("vision_config"); it2 != root.end() && it2->is_object()) {
        vis = &(*it2);
    } else if (const auto it3 = text.find("vision_encoder"); it3 != text.end() && it3->is_object()) {
        vis = &(*it3);
    }
    if (vis != nullptr) {
        arch.has_vision = true;
        cfg.has_vision = true;
        arch.vision.num_layers = json_int(*vis, "n_layers", json_int(*vis, "num_hidden_layers", k_vision_layers));
        arch.vision.hidden = json_int(*vis, "hidden_size", k_vision_hidden);
        arch.vision.heads = json_int(*vis, "n_heads", json_int(*vis, "num_attention_heads", k_vision_heads));
        arch.vision.head_dim = json_int(*vis, "head_dim", arch.vision.hidden / std::max(1, arch.vision.heads));
        arch.vision.ffn_hidden = json_int(*vis, "intermediate_size", k_vision_ffn);
        arch.vision.patch_size = json_int(*vis, "patch_size", k_vision_patch_size);
        arch.vision.spatial_merge = json_int(*vis, "spatial_merge_size", k_vision_spatial_merge);
        arch.vision.max_image_size = json_int(*vis, "max_image_size", k_vision_max_image_size);
        arch.vision.rope_theta = json_float(*vis, "rope_theta", k_vision_rope_theta);
        arch.vision.norm_eps = json_float(*vis, "norm_eps", k_vision_norm_eps);
        arch.vision.image_token_id = json_int(*vis, "image_token_id", k_img_token_id);
        arch.vision.image_break_id = json_int(*vis, "image_break_token_id", k_img_break_token_id);
        arch.vision.image_end_id = json_int(*vis, "image_end_token_id", k_img_end_token_id);
        arch.vision.gelu_tanh = json_bool(*vis, "gelu_tanh", true);
    } else {
        arch.has_vision = false;
        cfg.has_vision = false;
    }

    validate_arch_config(arch);
    return arch;
}

ArchConfig parse_arch_gguf(const weights::gguf::File& file, std::string_view pfx) {
    ArchConfig arch{};
    arch.base = default_nano_model_config();
    ModelConfig& cfg = arch.base;

    parse_common_gguf(file, pfx, cfg);

    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    int total_blocks = gguf_int(file, pfx, "block_count", cfg.num_layers);
    if (nextn > 0 && total_blocks > nextn) {
        total_blocks -= nextn;
        arch.mtp.enabled = true;
        arch.mtp.n_layers = nextn;
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(arch.mtp.depth, 6);
    } else {
        arch.mtp.enabled = false;
        cfg.has_mtp = false;
        cfg.max_mtp_depth = 0;
    }

    const auto kv_arr = gguf_u64_arr(file, pfx, "attention.head_count_kv");
    const auto ffn_arr = gguf_u64_arr(file, pfx, "feed_forward_length");
    const auto exp_ffn_arr = gguf_u64_arr(file, pfx, "expert_feed_forward_length");

    if (!kv_arr.empty() || !ffn_arr.empty() || !exp_ffn_arr.empty()) {
        arch.schedule = schedule_from_gguf_arrays(total_blocks, kv_arr, ffn_arr, exp_ffn_arr);
        int nz_kv = 0;
        for (uint64_t v : kv_arr) {
            if (v > 0) {
                nz_kv = static_cast<int>(v);
                break;
            }
        }
        if (nz_kv > 0) cfg.kv_heads = nz_kv;
        int nz_dense = 0;
        for (uint64_t v : ffn_arr) {
            if (v > 0) {
                nz_dense = static_cast<int>(v);
                break;
            }
        }
        if (nz_dense > 0) arch.dense_inter_size = nz_dense;
        int nz_exp = 0;
        for (uint64_t v : exp_ffn_arr) {
            if (v > 0) {
                nz_exp = static_cast<int>(v);
                break;
            }
        }
        if (nz_exp > 0) {
            arch.moe_inter_size = nz_exp;
            cfg.inter_size = nz_exp;
            cfg.shared_inter_size = nz_exp;
        }
    } else {
        const std::string pat_key = std::string(pfx) + "hybrid_layer_pattern";
        if (const auto pat = file.kv_string(pat_key); pat.has_value() && !pat->empty()) {
            arch.schedule = parse_hybrid_pattern(*pat);
        } else {
            arch.schedule = parse_hybrid_pattern(k_nano_pattern);
        }
    }

    cfg.num_layers = arch.schedule.num_blocks();
    cfg.num_visits = arch.schedule.num_blocks();
    cfg.full_visits = arch.schedule.num_dsa;
    cfg.sliding_visits = 0;
    cfg.rope_kind = RopeKind::none;
    cfg.rotary_dim = 0;
    cfg.vocab_padded = cfg.vocab_size;

    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    arch.indexer_norm_eps = gguf_float(file, pfx, "attention.layer_norm_epsilon", arch.indexer_norm_eps);
    arch.moe_latent_dim = gguf_int(file, pfx, "moe_latent_size", arch.moe_latent_dim);
    arch.num_shared_experts = gguf_int(file, pfx, "expert_shared_count", arch.num_shared_experts);
    cfg.routed_scaling_factor = gguf_float(file, pfx, "expert_weights_scale", cfg.routed_scaling_factor);

    if (const auto norm_b = file.kv_bool(std::string(pfx) + "expert_weights_norm")) {
        arch.expert_weights_norm = *norm_b;
    }

    if (const auto rbs = file.kv_string(std::string(pfx) + "router_bias_space")) {
        cfg.router_score = parse_router_bias_space(*rbs);
    }

    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_k_heads);
    const int ssm_inner = gguf_int(file, pfx, "ssm.inner_size", cfg.gdn_v_heads * arch.gdp_v_head_dim);
    if (cfg.gdn_v_heads > 0 && ssm_inner > 0 && (ssm_inner % cfg.gdn_v_heads) == 0) {
        arch.gdp_v_head_dim = ssm_inner / cfg.gdn_v_heads;
    }
    if (const auto dm = file.kv_f64(std::string(pfx) + "ssm.decay_min")) {
        arch.gdp_decay_min = static_cast<float>(*dm);
    }

    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = 1;
    cfg.indexer_head_dim = gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    cfg.indexer_compress_ratio = 1;

    if (const auto cap = file.kv_f64(std::string(pfx) + "final_logit_softcapping")) {
        const float c = static_cast<float>(*cap);
        if (!std::isfinite(c) || c <= 0.0f) {
            throw std::invalid_argument("nemochonk: invalid final_logit_softcapping");
        }
        arch.softmax_tanh_gating = c;
    }

    if (arch.mtp.enabled) {
        arch.mtp.dsa_heads = cfg.indexer_q_heads;
        arch.mtp.dsa_head_dim = cfg.indexer_head_dim;
        arch.mtp.dsa_topk = cfg.indexer_budget;
        arch.mtp.dsa_norm_eps = arch.indexer_norm_eps;
        const int mtp_bid = arch.schedule.num_blocks();
        const bool has_enorm =
            file.find(gguf_block_key(mtp_bid, "nextn.enorm.weight")) != nullptr;
        arch.mtp.norm_strategy = has_enorm ? MtpNormMode::megatron : MtpNormMode::eagle;
        arch.mtp.is_moe =
            file.find(gguf_block_key(mtp_bid, "ffn_gate_inp.weight")) != nullptr;
        arch.mtp.shortcut_moe =
            file.find(gguf_block_key(mtp_bid, "ffn_pre_exp_norm.weight")) != nullptr;
    }

    arch.has_vision = true;
    cfg.has_vision = true;
    parse_vision_gguf_metadata(file, arch.vision);

    validate_arch_config(arch);
    return arch;
}

void parse_vision_gguf_metadata(const weights::gguf::File& file, VisionConfig& vision) noexcept {
    vision.num_layers = gguf_int(file, "clip.vision.", "block_count", vision.num_layers);
    vision.hidden = gguf_int(file, "clip.vision.", "embedding_length", vision.hidden);
    vision.heads = gguf_int(file, "clip.vision.", "attention.head_count", vision.heads);
    vision.head_dim = vision.hidden / std::max(1, vision.heads);
    vision.ffn_hidden = gguf_int(file, "clip.vision.", "feed_forward_length", vision.ffn_hidden);
    vision.patch_size = gguf_int(file, "clip.vision.", "patch_size", vision.patch_size);
    vision.spatial_merge =
        gguf_int(file, "clip.vision.", "spatial_merge_size", vision.spatial_merge);
    const int preproc_img = gguf_int(file, "clip.vision.", "preproc_image_size", 0);
    vision.max_image_size = gguf_int(
        file, "clip.vision.", "image_size", preproc_img > 0 ? preproc_img : vision.max_image_size);
    vision.norm_eps =
        gguf_float(file, "clip.vision.", "attention.layer_norm_epsilon", vision.norm_eps);
    vision.rope_theta = gguf_float(file, "clip.", "rope.freq_base", vision.rope_theta);
}

bool has_vision_weights(const std::filesystem::path& path) {
    return models::bundle_has_vision_tensors(path, &is_vision_key);
}

std::optional<std::filesystem::path> find_mmproj_gguf(const std::filesystem::path& model_path,
                                                      const ModelConfig* model_cfg) {
    if (model_path.empty()) return std::nullopt;
    if (model_cfg != nullptr) {
        return vision::find_compatible_mmproj(model_path, *model_cfg);
    }
    for (const auto& cand :
         weights::checkpoint::probe_sidecar_ggufs(model_path, &weights::checkpoint::is_mmproj_gguf, true)) {
        if (has_vision_weights(cand)) return cand;
    }
    return std::nullopt;
}

ArchConfig load_arch_config(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        const std::string arch_name(
            pg->gguf->kv_string("general.architecture").value_or("nemochonk"));
        ArchConfig arch = parse_arch_gguf(*pg->gguf, arch_name + ".");
        if (const auto vpath = find_mmproj_gguf(resolved, &arch.base); vpath.has_value()) {
            try {
                if (auto vpg = weights::checkpoint::open_gguf_meta(*vpath)) {
                    parse_vision_gguf_metadata(*vpg->gguf, arch.vision);
                    validate_arch_config(arch);
                }
            } catch (...) {
            }
        }
        return arch;
    }
    if (const auto text = weights::checkpoint::read_optional_meta_text(resolved, "params.json")) {
        const nlohmann::json j = parse::json_checked<nlohmann::json>(*text);
        const nlohmann::json& sub =
            (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
        return parse_arch_json(JsonProbeView{j, sub});
    }
    if (const auto text = weights::checkpoint::read_optional_meta_text(resolved, "config.json")) {
        const nlohmann::json j = parse::json_checked<nlohmann::json>(*text);
        const nlohmann::json& sub =
            (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
        return parse_arch_json(JsonProbeView{j, sub});
    }
    throw std::runtime_error("nemochonk: missing GGUF, params.json, or config.json at " +
                             resolved.string());
}

std::optional<std::string> mtp_projection_stem(const weights::checkpoint::Bundle& bundle, int trunk_blocks) {
    if (weights::has_weight_stem(bundle, "mtp_linear")) return "mtp_linear";
    const auto block_projection = [&](std::string_view suffix) -> std::optional<std::string> {
        if (trunk_blocks >= 0) {
            auto stem = gguf_block_key(trunk_blocks, suffix);
            if (weights::has_weight_stem(bundle, stem)) return stem;
        } else {
            for (const auto& tensor : bundle.tensors()) {
                if (!tensor.name.ends_with(".eh_proj.weight")) continue;
                const int index = parse_layer_index_with_prefix(tensor.name, "blk.");
                if (index < 0) continue;
                auto stem = gguf_block_key(index, suffix);
                if (tensor.name == stem + ".weight") return stem;
            }
        }
        return std::nullopt;
    };
    if (auto stem = block_projection("nextn.eh_proj")) return stem;
    for (const auto* stem : {"mtp.eh_proj", "language_model.mtp.eh_proj", "mtp.layers.0.eh_proj",
                             "language_model.mtp.layers.0.eh_proj"}) {
        if (weights::has_weight_stem(bundle, stem)) return stem;
    }
    if (auto stem = block_projection("eh_proj")) return stem;
    return std::nullopt;
}

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    try {
        return mtp_projection_stem(weights::checkpoint::Bundle(path), -1).has_value();
    } catch (...) {
        return false;
    }
}

namespace {

spec::Kind drafter_for_path(const std::filesystem::path& path) {
    if (spec::dflash2::is_dflash2_checkpoint(path)) return spec::Kind::dflash2;
    return is_nemochonk_mtp_checkpoint(path) ? spec::Kind::hybrid : spec::Kind::none;
}

}  // namespace

static vision::Layout probe_vision(const weights::checkpoint::Bundle& bundle,
                                        const FootprintProbeInput& in) {
    if (!vision::find_first(bundle, {"vision_encoder.patch_conv.weight",
                                          "mm_embeddings.vision_encoder.patch_conv.weight",
                                          "v.patch_embd.weight"})) return {};
    if (!vision::has_projection(bundle, {"vision_language_adapter.w_out.weight",
                                              "vision_language_projection.2.weight", "mm.2.weight"},
                                     in.config.hidden, in.config.hidden)) return {};
    auto arch = load_arch_config(in.model_path);
    if (!arch.has_vision) return {};
    if (const auto* gf = bundle.gguf()) parse_vision_gguf_metadata(*gf, arch.vision);
    return plan_vision_weights(arch.vision, in.config.hidden).tower.footprint();
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::nemochonk,
        .name = "nemochonk",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_nemochonk_footprint,
        .warm_graph_profile = &warm_graph_profile,
        .matches_json = &matches_json,
        .default_sampling = &default_sampling,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = spec::Kind::mtp,
                .default_drafter_requires_mtp = true,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(spec::Kind::none, spec::Kind::mtp, spec::Kind::dflash2,
                                 spec::Kind::suffix, spec::Kind::hybrid),
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 8,
                .batch = {.max_slots = 32, .recommended_max_slots = 32,
                          .checkpoint_slots = nn::k_max_checkpoint_slots,
                          .max_spec_verify_rows = nn::k_max_spec_verify_rows},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::nemochonk
