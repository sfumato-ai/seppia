#include "models/muse_glimmer/probe.h"

#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "core/math.h"
#include "core/json.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "spec/dflash2/config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/schema.h"
#include "weights/bundle.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("muse_glimmer") != std::string_view::npos ||
           lower_arch.find("muse-glimmer") != std::string_view::npos ||
           lower_arch.find("museglimmer") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return default_model_config(); }

int infer_periodic_full_interval(std::span<const uint8_t> is_sliding) noexcept {
    const int n = static_cast<int>(is_sliding.size());
    if (n <= 0) return 0;
    int first_full = -1;
    for (int i = 0; i < n; ++i) {
        if (is_sliding[static_cast<std::size_t>(i)] == 0u) {
            first_full = i;
            break;
        }
    }
    if (first_full < 0) return 0;
    const int interval = first_full + 1;
    for (int i = 0; i < n; ++i) {
        const bool expected_sliding = ((i + 1) % interval) != 0;
        if ((is_sliding[static_cast<std::size_t>(i)] != 0u) != expected_sliding) return 0;
    }
    return interval;
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    cfg = parse_arch_json(view).to_model_config();
}

void parse_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    cfg = parse_arch_gguf(file, pfx).to_model_config();
}

ArchParams arch_from_model_config(const ModelConfig& cfg) {
    ArchParams arch{};
    if (cfg.hidden > 0) arch.hidden = cfg.hidden;
    if (cfg.num_layers > 0) arch.num_layers = cfg.num_layers;
    if (cfg.q_heads > 0) arch.q_heads = cfg.q_heads;
    if (cfg.kv_heads > 0) arch.kv_heads = cfg.kv_heads;
    if (cfg.head_dim > 0) arch.head_dim = cfg.head_dim;
    if (cfg.inter_size > 0) arch.inter_size = cfg.inter_size;
    if (cfg.vocab_size > 0) arch.vocab_size = cfg.vocab_size;
    if (cfg.sliding_window > 0) arch.sliding_window_tokens = cfg.sliding_window;
    if (cfg.full_attn_interval > 0) arch.full_attn_interval = cfg.full_attn_interval;
    if (cfg.orig_max_pos > 0) arch.max_pos_tokens = cfg.orig_max_pos;
    if (cfg.rope_theta > 0.0f) arch.rope_theta = cfg.rope_theta;
    if (cfg.rms_norm_eps > 0.0f) arch.rms_norm_eps = cfg.rms_norm_eps;
    if (cfg.rope_kind == RopeKind::neox || cfg.rope_kind == RopeKind::interleaved) {
        arch.rope_kind = cfg.rope_kind;
    }
    arch.has_vision = cfg.has_vision;
    arch.populate_default_schedule();
    return arch;
}

constexpr TensorNamingSchema k_muse_glimmer_schema = standard_tensor_schema();

std::size_t estimate_prefill_scratch_bytes(const ArchParams& arch, int chunk_tokens) noexcept {
    constexpr std::size_t k_align = 256;
    const std::size_t rows = static_cast<std::size_t>(std::max(chunk_tokens, 64));
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, arch.hidden));
    const std::size_t inter = static_cast<std::size_t>(std::max(1, arch.inter_size));
    const std::size_t q_dim = static_cast<std::size_t>(std::max(1, arch.q_dim()));
    const std::size_t kv_dim = static_cast<std::size_t>(std::max(1, arch.kv_dim()));
    const std::size_t qkvg_dim = static_cast<std::size_t>(std::max(1, arch.qkvg_dim()));
    const std::size_t win_tail =
        arch.num_sliding_layers() > 0 && arch.sliding_window_tokens > 0
            ? static_cast<std::size_t>(arch.sliding_window_tokens - 1)
            : std::size_t{0};

    auto bf16_buf = [&](std::size_t r, std::size_t c) noexcept -> std::size_t {
        return math::align_up(mem::sat_mul(mem::sat_mul(r, c), sizeof(uint16_t)), k_align);
    };

    const std::size_t outer = mem::sat_mul(std::size_t{3}, bf16_buf(rows, hidden));
    const std::size_t qkv_and_attn = mem::sat_add(
        mem::sat_add(bf16_buf(rows, qkvg_dim), mem::sat_mul(std::size_t{2}, bf16_buf(rows, q_dim))),
        mem::sat_mul(std::size_t{2}, bf16_buf(rows, kv_dim)));
    const std::size_t swa_stage =
        win_tail > 0 ? mem::sat_mul(std::size_t{2}, bf16_buf(mem::sat_add(win_tail, rows), kv_dim))
                     : std::size_t{0};
    const std::size_t swa_peak = mem::sat_add(
        mem::sat_add(qkv_and_attn, swa_stage), seppia::kernels::blas::k_default_workspace_bytes);
    const std::size_t tail_headroom = mem::sat_mul(std::size_t{2}, bf16_buf(std::size_t{1}, hidden));
    const std::size_t mlp_peak = mem::sat_add(
        mem::sat_add(mem::sat_mul(std::size_t{2}, bf16_buf(rows, inter)), tail_headroom),
        seppia::kernels::blas::k_default_workspace_bytes);
    return mem::sat_add(outer, std::max(swa_peak, mlp_peak));
}

mem::ModelFootprint compute_footprint(const FootprintProbeInput& in) {
    ArchParams arch{};
    if (!in.model_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(in.model_path, ec) && !ec) {
            arch = load_arch_params(in.model_path);
        } else {
            arch = in.config.hidden > 0 ? arch_from_model_config(in.config) : default_arch_params();
        }
    } else {
        arch = in.config.hidden > 0 ? arch_from_model_config(in.config) : default_arch_params();
    }

    FootprintProbeInput eff = in;
    eff.config = arch.to_model_config();
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const weights::checkpoint::Bundle& bundle) {
        if (f32_vector(tensor.src.name)) return weights::vector_planes<float>(tensor.src.numel());
        if (!tensor.floating() && tensor.src.source_container == weights::Container::safetensors) {
            FootprintProbeInput native_in = input;
            native_in.profile.precision.dense = weights::QuantFormat::bf16;
            if (const auto* target = tensor.folded_linear()) {
                return folded_layout(tensor, *target, native_in, bundle,
                                     ProjectionConfig{.native_fp8 = true});
            }
            if (auto scaled = scaled_projection_layout(
                    tensor, native_in, bundle, ProjectionConfig{.native_fp8 = true})) {
                return *scaled;
            }
        }
        if (tensor.role == DenseRole::embed) return tensor.encoded();
        if (tensor.floating() && tensor.role == DenseRole::dense) {
            return tensor.row_quant(input.profile.precision.dense);
        }
        return tensor.encoded(input.facts.cc_major >= 8, true);
    };
    const auto adapters = [&](const weights::checkpoint::Bundle& bundle) {
        return open_adapters(arch, WeightNames(bundle, arch), eff.loras);
    };
    mem::ModelFootprint fp = probe_standard_footprint(
        eff, k_muse_glimmer_schema, nullptr, select,
        {.host_embed = HostEmbedMode::native_or_bf16, .fold_policy = {.native_fp8 = true}},
        adapters);
    fp.supports_nvme_experts = false;

    const int eff_chunk = in.profile.prefill_chunk_tokens > 0
                              ? in.profile.prefill_chunk_tokens
                              : mem::Profile{}.prefill_chunk_tokens;
    const int min_chunk = std::min(eff_chunk, 512);
    const std::size_t swa_bytes = swa_ring_slot_bytes(arch);
    const FamilyFootprintSpec spec{
        .kv_layout = KvLayoutKind::gqa_qsa,
        .supported_kv_mask = k_gqa_kv_mask,
        .prefer_default_kv = true,
        .full_layers = arch.num_full_layers(),
        .page_tokens = seppia::kernels::attn::k_kv_page_tokens,
        .family_checkpoint_bytes = swa_bytes,
        .family_has_checkpoints = (swa_bytes > 0),
        .seal_fixed_extra_bytes = estimate_seal_stash_arena_bytes(arch, kv::Format::seal4),
        .vmm_grow_chunk_bytes = std::size_t{2} << 20,
        .min_prefill_chunk_tokens = min_chunk,
        .min_verify_rows = k_max_decode_m,
    };
    finalize_family_footprint(fp, spec, eff);

    fp.aliases_prefill_decode_scratch = true;
    fp.max_prefill_chunk_tokens = eff_chunk;
    const std::size_t q8_ws_bytes = seppia::kernels::dense::q8_workspace_bytes();
    const std::size_t base_preferred_scratch = fp.prefill.preferred_bytes;
    const auto prefill_bytes_for = [&](int chunk,
                                       std::size_t scratch_floor) noexcept -> std::size_t {
        const std::size_t bound_bytes =
            estimate_bound_arena_bytes(arch, chunk, fp.drafter.tap_count);
        const std::size_t scratch_bytes =
            std::max(scratch_floor, estimate_prefill_scratch_bytes(arch, chunk));
        return mem::sat_add(scratch_bytes, mem::sat_add(q8_ws_bytes, bound_bytes));
    };
    const std::size_t min_prefill_bytes = prefill_bytes_for(min_chunk, std::size_t{128} << 20);
    const std::size_t full_prefill_bytes = prefill_bytes_for(eff_chunk, base_preferred_scratch);
    fp.prefill = mem::WorkingSet{min_prefill_bytes, std::max(min_prefill_bytes, full_prefill_bytes)};
    const std::size_t decode_bound_bytes =
        estimate_bound_arena_bytes(arch, k_max_decode_m, fp.drafter.tap_count);
    fp.decode_scratch_bytes = mem::sat_add(fp.decode_scratch_bytes, decode_bound_bytes);
    fp.warm_graphs = warm_graph_profile({
        .has_drafter = in.has_drafter,
        .record_taps = in.has_drafter,
        .use_trees = in.has_drafter,
    });

    return fp;
}

std::string strip_weight_tail(std::string_view name) {
    if (name.ends_with(".weight")) return std::string(name.substr(0, name.size() - 7u));
    if (name.ends_with(".weight_packed")) return std::string(name.substr(0, name.size() - 14u));
    return std::string(name);
}

ResolvedLinear inspect_linear(const weights::checkpoint::Bundle& b,
                              std::initializer_list<std::string_view> weight_candidates,
                              std::initializer_list<std::string_view> bias_candidates, int rows,
                              int cols) {
    ResolvedLinear r{};
    r.rows = rows;
    r.cols = cols;

    const weights::checkpoint::TensorInfo* bias_ti = vision::find_first(b, bias_candidates);
    if (bias_ti != nullptr) {
        r.bias_name = bias_ti->name;
        r.has_bias = true;
        r.bias_bytes = static_cast<std::size_t>(rows) * sizeof(uint16_t);
    }

    const auto* w_ti = vision::find_first(b, weight_candidates);
    for (const auto name : weight_candidates) {
        if (w_ti && w_ti->name != name) continue;
        if (const auto nv = weights::probe_nvfp4_dense(b, strip_weight_tail(name))) {
            r.weight_name = nv->weight;
            r.scale_name = nv->weight_scale;
            r.scale2_name = nv->weight_global_scale;
            r.format = weights::QuantFormat::nvfp4;
            r.invert_global = nv->invert_global;
            r.data_bytes = vision::product(rows, cols / 2);
            r.scales_bytes = vision::product(rows, cols / 16);
            SEPPIA_CHECK(cols % 16 == 0 && b.find(r.weight_name)->bytes == r.data_bytes &&
                             b.find(r.scale_name)->bytes == r.scales_bytes,
                         "muse_glimmer::vision: invalid NVFP4 dimensions");
            return r;
        }
    }
    SEPPIA_CHECK(w_ti != nullptr, "muse_glimmer::vision: missing required linear tensor");
    r.weight_name = w_ti->name;
    if (b.container() != weights::Container::gguf) {
        const auto stem = strip_weight_tail(r.weight_name);
        if (w_ti->storage == weights::Storage::fp8_e4m3) {
            const std::string s_inv = stem + ".weight_scale_inv";
            const weights::checkpoint::TensorInfo* sc_ti = b.find(s_inv);
            if (sc_ti != nullptr && weights::is_e8m0_scale_storage(sc_ti->storage) &&
                (cols % 32) == 0 &&
                sc_ti->bytes ==
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32)) {
                r.scale_name = s_inv;
                r.format = weights::QuantFormat::mxfp8;
                r.is_mxfp8 = true;
                r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                r.scales_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
                return r;
            }
        }
    }

    if (!weights::is_float_storage(w_ti->storage)) {
        const auto fmt_opt = weights::storage_to_quant_format(w_ti->storage);
        SEPPIA_CHECK(fmt_opt.has_value(),
                     "muse_glimmer::vision: unsupported quantized tensor " + w_ti->name);
        r.format = *fmt_opt;
        if (r.format == weights::QuantFormat::q8_0) {
            const std::size_t elems =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
            SEPPIA_CHECK((cols % 32) == 0, "muse_glimmer::vision: q8_0 cols not multiple of 32");
            r.is_q8_0_split = true;
            r.data_bytes = elems;
            r.scales_bytes = (elems / 32u) * sizeof(uint16_t);
            return r;
        }
        r.is_raw_quant = true;
        r.data_bytes = w_ti->bytes;
        return r;
    }

    r.format = weights::QuantFormat::bf16;
    r.data_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    return r;
}

VisionLinearSlot plan_linear_slot(Bump& b, const ResolvedLinear& r) {
    VisionLinearSlot slot{};
    slot.rows = r.rows;
    slot.cols = r.cols;
    slot.format = r.format;
    slot.data_off = vision::alloc_off(b, r.data_bytes);
    if (r.scales_bytes > 0) {
        slot.scales_off = vision::alloc_off(b, r.scales_bytes);
        slot.has_scales = true;
    }
    if (r.has_bias) {
        slot.bias_off = vision::alloc_off(b, r.bias_bytes);
        slot.has_bias = true;
    }
    return slot;
}

VisionLinearSlot plan_fused_qkv_slot(Bump& b, const ResolvedLinear& q, const ResolvedLinear& k,
                                     const ResolvedLinear& v) {
    VisionLinearSlot slot{};
    slot.rows = q.rows + k.rows + v.rows;
    slot.cols = q.cols;
    slot.format = q.format;
    slot.data_off =
        vision::alloc_off(b, vision::sum(q.data_bytes, vision::sum(k.data_bytes, v.data_bytes)));
    if (q.scales_bytes > 0) {
        slot.scales_off = vision::alloc_off(
            b, vision::sum(q.scales_bytes, vision::sum(k.scales_bytes, v.scales_bytes)));
        slot.has_scales = true;
    }
    if (q.has_bias) {
        slot.bias_off = vision::alloc_off(
            b, vision::sum(q.bias_bytes, vision::sum(k.bias_bytes, v.bias_bytes)));
        slot.has_bias = true;
    }
    return slot;
}

bool can_fuse_qkv(const ResolvedLinear& q, const ResolvedLinear& k,
                  const ResolvedLinear& v) noexcept {
    return q.format == k.format && k.format == v.format &&
           q.format != weights::QuantFormat::nvfp4 && q.has_bias == k.has_bias &&
           k.has_bias == v.has_bias && q.data_bytes == k.data_bytes &&
           k.data_bytes == v.data_bytes && q.scales_bytes == k.scales_bytes &&
           k.scales_bytes == v.scales_bytes && q.bias_bytes == k.bias_bytes &&
           k.bias_bytes == v.bias_bytes;
}

}  // namespace

VisionWeightPlan plan_vision_weights(const weights::checkpoint::Bundle& bundle,
                                     const VisionConfig& cfg, int llm_hidden) {
    if (cfg.num_layers <= 0 || cfg.hidden <= 0 || cfg.inter_size <= 0 ||
        cfg.adapter_dim <= 0 || llm_hidden <= 0 ||
        cfg.hidden > std::numeric_limits<int>::max() / 3 || cfg.merge_size != 2 ||
        cfg.max_tokens <= 0) {
        throw std::invalid_argument("muse_glimmer: invalid vision geometry");
    }
    VisionWeightPlan out{};
    const int d = cfg.hidden;
    const int inter = cfg.inter_size;
    const int patch_in = vision::area(cfg.patch_size, cfg.patch_size, 3);
    const int pos_entries = vision::area(cfg.pos_emb_size, cfg.pos_emb_size);
    const int merge_in = vision::area(cfg.merge_size, cfg.merge_size, d);
    (void)vision::area(patch_in, cfg.merge_size, cfg.merge_size);
    const int adapter_d = cfg.adapter_dim;

    Bump pro_b;
    out.layout.patch_w.rows = d;
    out.layout.patch_w.cols = patch_in;
    out.layout.patch_w.format = weights::QuantFormat::bf16;
    out.layout.patch_w.data_off = vision::alloc_off(
        pro_b,
        static_cast<std::size_t>(d) * static_cast<std::size_t>(patch_in) * sizeof(uint16_t));
    out.layout.pos_table_off = vision::alloc_off(
        pro_b,
        static_cast<std::size_t>(pos_entries) * static_cast<std::size_t>(d) * sizeof(uint16_t));
    out.layout.ln_pre_w_off = vision::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.ln_pre_b_off = vision::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.tower.prologue_bytes = pro_b.used_bytes();

    out.plans.resize(static_cast<std::size_t>(cfg.num_layers));
    out.layout.layers.resize(static_cast<std::size_t>(cfg.num_layers));
    out.layout.tower.layer_stride_bytes = 0;

    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string p0 = "model.vision_tower.layers." + std::to_string(l) + ".";
        const std::string p1 = "vision_tower.layers." + std::to_string(l) + ".";
        const std::string gp = "v.blk." + std::to_string(l) + ".";

        VisionLayerPlan& lp = out.plans[static_cast<std::size_t>(l)];
        lp.wq = inspect_linear(
            bundle, {p0 + "attn.q_proj.weight", p1 + "attn.q_proj.weight", gp + "attn_q.weight"},
            {p0 + "attn.q_proj.bias", p1 + "attn.q_proj.bias", gp + "attn_q.bias"}, d, d);
        lp.wk = inspect_linear(
            bundle, {p0 + "attn.k_proj.weight", p1 + "attn.k_proj.weight", gp + "attn_k.weight"},
            {p0 + "attn.k_proj.bias", p1 + "attn.k_proj.bias", gp + "attn_k.bias"}, d, d);
        lp.wv = inspect_linear(
            bundle, {p0 + "attn.v_proj.weight", p1 + "attn.v_proj.weight", gp + "attn_v.weight"},
            {p0 + "attn.v_proj.bias", p1 + "attn.v_proj.bias", gp + "attn_v.bias"}, d, d);
        lp.wo = inspect_linear(
            bundle, {p0 + "attn.proj.weight", p1 + "attn.proj.weight", gp + "attn_out.weight"},
            {p0 + "attn.proj.bias", p1 + "attn.proj.bias", gp + "attn_out.bias"}, d, d);
        lp.fc1 = inspect_linear(
            bundle, {p0 + "mlp.fc1.weight", p1 + "mlp.fc1.weight", gp + "ffn_up.weight"},
            {p0 + "mlp.fc1.bias", p1 + "mlp.fc1.bias", gp + "ffn_up.bias"}, inter, d);
        lp.fc2 = inspect_linear(
            bundle, {p0 + "mlp.fc2.weight", p1 + "mlp.fc2.weight", gp + "ffn_down.weight"},
            {p0 + "mlp.fc2.bias", p1 + "mlp.fc2.bias", gp + "ffn_down.bias"}, d, inter);

        Bump lb;
        VisionLayerOffsets& ld = out.layout.layers[static_cast<std::size_t>(l)];
        ld.ln1_w = vision::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln1_b = vision::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_w = vision::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_b = vision::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.has_fused_qkv = can_fuse_qkv(lp.wq, lp.wk, lp.wv);
        if (ld.has_fused_qkv) {
            ld.wqkv = plan_fused_qkv_slot(lb, lp.wq, lp.wk, lp.wv);
        } else {
            ld.wq = plan_linear_slot(lb, lp.wq);
            ld.wk = plan_linear_slot(lb, lp.wk);
            ld.wv = plan_linear_slot(lb, lp.wv);
        }
        ld.wo = plan_linear_slot(lb, lp.wo);
        ld.fc1 = plan_linear_slot(lb, lp.fc1);
        ld.fc2 = plan_linear_slot(lb, lp.fc2);
        ld.layer_bytes = lb.used_bytes();
        out.layout.tower.layer_stride_bytes =
            std::max(out.layout.tower.layer_stride_bytes, ld.layer_bytes);
    }

    out.ep_fc1 = inspect_linear(
        bundle, {"model.vision_adapter.fc1.weight", "vision_adapter.fc1.weight", "mm.0.weight"},
        {"model.vision_adapter.fc1.bias", "vision_adapter.fc1.bias", "mm.0.bias"}, adapter_d,
        merge_in);
    out.ep_fc2 = inspect_linear(
        bundle, {"model.vision_adapter.fc2.weight", "vision_adapter.fc2.weight", "mm.1.weight"},
        {"model.vision_adapter.fc2.bias", "vision_adapter.fc2.bias", "mm.1.bias"}, adapter_d,
        adapter_d);
    out.ep_proj = inspect_linear(
        bundle, {"model.vision_projection.weight", "vision_projection.weight", "mm.2.weight"},
        {"model.vision_projection.bias", "vision_projection.bias", "mm.2.bias"}, llm_hidden,
        adapter_d);

    Bump ep_b;
    out.layout.ln_post_w_off = vision::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.ln_post_b_off = vision::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.adapter_fc1 = plan_linear_slot(ep_b, out.ep_fc1);
    out.layout.adapter_fc2 = plan_linear_slot(ep_b, out.ep_fc2);
    out.layout.vision_proj = plan_linear_slot(ep_b, out.ep_proj);
    out.layout.tower.epilogue_bytes = ep_b.used_bytes();
    out.layout.tower.finalize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        out.layout.layers[static_cast<std::size_t>(l)].layer_off = vision::sum(
            out.layout.tower.layers_off, vision::product(l, out.layout.tower.layer_stride_bytes));
    }

    return out;
}

ArchParams parse_arch_json(const JsonProbeView& view) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    if (!text.is_object()) {
        throw std::invalid_argument("muse_glimmer: text config JSON must be an object");
    }

    ArchParams arch{};
    arch.hidden = json_int(text, "hidden_size", arch.hidden);
    arch.num_layers = json_int(text, "num_hidden_layers", arch.num_layers);
    arch.q_heads = json_int(text, "num_attention_heads", arch.q_heads);
    arch.kv_heads = json_int(text, "num_key_value_heads", arch.kv_heads);
    const int derived_hd = (arch.q_heads > 0 && arch.hidden > 0) ? (arch.hidden / arch.q_heads) : 0;
    arch.head_dim = json_int(text, "head_dim", derived_hd > 0 ? derived_hd : arch.head_dim);
    arch.inter_size = json_int(text, "intermediate_size", arch.inter_size);
    arch.vocab_size = json_int(text, "vocab_size", arch.vocab_size);
    arch.sliding_window_tokens = json_int(text, "sliding_window", arch.sliding_window_tokens);
    arch.max_pos_tokens = json_int(text, "max_position_embeddings", arch.max_pos_tokens);
    arch.rms_norm_eps = json_float(text, "rms_norm_eps", arch.rms_norm_eps);
    arch.post_norm_eps = json_float(text, "post_norm_eps", arch.post_norm_eps);
    arch.qk_scale_factor = json_float(text, "qk_scale_factor", arch.qk_scale_factor);
    arch.output_multiplier = json_float(text, "output_multiplier", arch.output_multiplier);
    arch.final_logit_softcapping =
        json_float(text, "final_logit_softcapping", arch.final_logit_softcapping);
    arch.rope_theta = json_float(text, "rope_theta", arch.rope_theta);
    if (const auto it = text.find("rope_parameters"); it != text.end() && it->is_object()) {
        arch.rope_theta = json_float(*it, "rope_theta", arch.rope_theta);
    }
    arch.rope_kind = RopeKind::neox;
    arch.has_centered_layer_norms = true;
    arch.has_vision = root.contains("vision_config") && root["vision_config"].is_object();
    arch.image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", arch.image_token_id));

    const auto lt_it = text.find("layer_types");
    const bool has_layer_types = lt_it != text.end();
    if (has_layer_types) {
        if (!lt_it->is_array() || static_cast<int>(lt_it->size()) != arch.num_layers) {
            throw std::invalid_argument(
                "muse_glimmer: layer_types must be an array matching num_hidden_layers");
        }
        arch.is_sliding.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            const auto& elem = (*lt_it)[static_cast<std::size_t>(i)];
            if (!elem.is_string()) {
                throw std::invalid_argument("muse_glimmer: layer_types entries must be strings");
            }
            const std::string& kind = elem.get_ref<const std::string&>();
            if (kind == "sliding_attention") {
                arch.is_sliding[static_cast<std::size_t>(i)] = 1u;
            } else if (kind == "full_attention") {
                arch.is_sliding[static_cast<std::size_t>(i)] = 0u;
            } else {
                throw std::invalid_argument("muse_glimmer: unsupported layer_types entry '" +
                                            kind + "'");
            }
        }
    }

    const auto lrt_it = text.find("layer_rope_theta");
    const bool has_layer_rope_theta = lrt_it != text.end();
    if (has_layer_rope_theta) {
        if (!lrt_it->is_array() || static_cast<int>(lrt_it->size()) != arch.num_layers) {
            throw std::invalid_argument(
                "muse_glimmer: layer_rope_theta must be an array matching num_hidden_layers");
        }
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            const auto& elem = (*lrt_it)[static_cast<std::size_t>(i)];
            if (!elem.is_number()) {
                throw std::invalid_argument(
                    "muse_glimmer: layer_rope_theta entries must be numbers");
            }
            arch.layer_rope_theta[static_cast<std::size_t>(i)] = elem.get<float>();
        }
    }

    if (!has_layer_types && !has_layer_rope_theta) {
        arch.populate_default_schedule();
    } else if (has_layer_types && !has_layer_rope_theta) {
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.layer_rope_theta[static_cast<std::size_t>(i)] =
                arch.is_sliding[static_cast<std::size_t>(i)] != 0u ? arch.rope_theta : 0.0f;
        }
    } else if (!has_layer_types && has_layer_rope_theta) {
        arch.is_sliding.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.is_sliding[static_cast<std::size_t>(i)] =
                arch.layer_rope_theta[static_cast<std::size_t>(i)] > 0.0f ? 1u : 0u;
        }
    }

    arch.full_attn_interval = infer_periodic_full_interval(arch.is_sliding);
    arch.validate();
    return arch;
}

ArchParams parse_arch_gguf(const weights::gguf::File& file, std::string_view prefix) {
    ArchParams arch{};
    arch.hidden = gguf_int(file, prefix, "embedding_length", arch.hidden);
    arch.num_layers = gguf_int(file, prefix, "block_count", arch.num_layers);
    arch.q_heads = gguf_int(file, prefix, "attention.head_count", arch.q_heads);
    arch.kv_heads = gguf_int(file, prefix, "attention.head_count_kv", arch.kv_heads);
    const int derived_hd = (arch.q_heads > 0 && arch.hidden > 0) ? (arch.hidden / arch.q_heads) : 0;
    arch.head_dim = gguf_int(file, prefix, "attention.key_length",
                             derived_hd > 0 ? derived_hd : arch.head_dim);
    arch.inter_size = gguf_int(file, prefix, "feed_forward_length", arch.inter_size);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
        toks != nullptr && !toks->empty()) {
        arch.vocab_size = static_cast<int>(toks->size());
    }
    if (const int kv_vocab = gguf_int(file, prefix, "vocab_size", 0); kv_vocab > 0) {
        arch.vocab_size = kv_vocab;
    }
    arch.sliding_window_tokens =
        gguf_int(file, prefix, "attention.sliding_window", arch.sliding_window_tokens);
    arch.max_pos_tokens = gguf_int(file, prefix, "context_length", arch.max_pos_tokens);
    const float base_theta = gguf_float(file, prefix, "rope.freq_base", arch.rope_theta);
    arch.rope_theta = gguf_float(file, prefix, "rope.freq_base_swa", base_theta);
    arch.rms_norm_eps =
        gguf_float(file, prefix, "attention.layer_norm_rms_epsilon", arch.rms_norm_eps);
    arch.post_norm_eps =
        gguf_float(file, prefix, "attention.post_norm_rms_epsilon", arch.post_norm_eps);
    arch.qk_scale_factor = gguf_float(file, prefix, "attention.qk_scale", arch.qk_scale_factor);
    arch.output_multiplier = gguf_float(file, prefix, "logit_scale", arch.output_multiplier);
    arch.final_logit_softcapping =
        gguf_float(file, prefix, "final_logit_softcapping", arch.final_logit_softcapping);
    arch.rope_kind = RopeKind::interleaved;
    arch.has_centered_layer_norms = false;
    arch.has_vision = false;

    std::vector<uint8_t> pattern = parse_gguf_u8_flag_array(
        file, prefix, "attention.sliding_window_pattern", arch.num_layers, "muse_glimmer");
    if (!pattern.empty()) {
        arch.is_sliding = std::move(pattern);
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.layer_rope_theta[static_cast<std::size_t>(i)] =
                arch.is_sliding[static_cast<std::size_t>(i)] != 0u ? arch.rope_theta : 0.0f;
        }
    } else {
        arch.populate_default_schedule();
    }

    arch.full_attn_interval = infer_periodic_full_interval(arch.is_sliding);
    arch.validate();
    return arch;
}

ArchParams load_arch_params(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        const std::string arch_name(
            pg->gguf->kv_string("general.architecture").value_or("muse-glimmer"));
        const std::string pfx = arch_name.empty() ? std::string() : arch_name + ".";
        return parse_arch_gguf(*pg->gguf, pfx);
    }
    if (const auto cfg_text = weights::checkpoint::read_optional_meta_text(resolved, "config.json")) {
        const nlohmann::json root = parse::json_checked<nlohmann::json>(*cfg_text);
        const nlohmann::json& text =
            (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                              : root;
        return parse_arch_json(JsonProbeView{root, text});
    }
    return default_arch_params();
}

namespace {

void apply_vision_json(const nlohmann::json& vcfg, VisionConfig& cfg) {
    if (!vcfg.is_object()) return;
    cfg.num_layers = json_int(vcfg, "num_hidden_layers", json_int(vcfg, "depth", cfg.num_layers));
    cfg.hidden = json_int(vcfg, "hidden_size", cfg.hidden);
    cfg.heads = json_int(vcfg, "num_attention_heads", cfg.heads);
    const int derived_hd =
        (cfg.heads > 0 && cfg.hidden > 0 && (cfg.hidden % cfg.heads) == 0)
            ? (cfg.hidden / cfg.heads)
            : cfg.head_dim;
    cfg.head_dim = json_int(vcfg, "head_dim", derived_hd);
    cfg.inter_size = json_int(vcfg, "intermediate_size", cfg.inter_size);
    cfg.patch_size = json_int(vcfg, "patch_size", cfg.patch_size);
    cfg.merge_size =
        json_int(vcfg, "spatial_merge_size", json_int(vcfg, "merge_size", cfg.merge_size));
    const int prev_pos = cfg.pos_emb_size;
    cfg.pos_emb_size = json_int(vcfg, "pos_emb_size", cfg.pos_emb_size);
    if (cfg.pos_emb_size != prev_pos) cfg.window_patches = cfg.pos_emb_size;
    cfg.window_patches =
        json_int(vcfg, "window_patches", json_int(vcfg, "window_size", cfg.window_patches));
    cfg.max_tokens =
        json_int(vcfg, "max_tokens", json_int(vcfg, "max_image_tokens", cfg.max_tokens));
    cfg.adapter_dim = json_int(
        vcfg, "adapter_dim",
        json_int(vcfg, "projector_hidden_size",
                 json_int(vcfg, "vision_adapter_dim", cfg.adapter_dim)));
    cfg.rope_theta = json_float(vcfg, "rope_theta", cfg.rope_theta);
    cfg.norm_eps = json_float(vcfg, "layer_norm_eps", json_float(vcfg, "norm_eps", cfg.norm_eps));
}

void apply_vision_gguf(const weights::gguf::File& file, VisionConfig& cfg) {
    constexpr std::string_view k_pfx = "clip.vision.";
    cfg.num_layers = gguf_int(file, k_pfx, "block_count", cfg.num_layers);
    cfg.hidden = gguf_int(file, k_pfx, "embedding_length", cfg.hidden);
    cfg.heads = gguf_int(file, k_pfx, "attention.head_count", cfg.heads);
    const int derived_hd =
        (cfg.heads > 0 && cfg.hidden > 0 && (cfg.hidden % cfg.heads) == 0)
            ? (cfg.hidden / cfg.heads)
            : cfg.head_dim;
    cfg.head_dim = gguf_int(file, k_pfx, "attention.key_length", derived_hd);
    cfg.inter_size = gguf_int(file, k_pfx, "feed_forward_length", cfg.inter_size);
    cfg.patch_size = gguf_int(file, k_pfx, "patch_size", cfg.patch_size);
    cfg.merge_size = gguf_int(file, k_pfx, "spatial_merge_size", cfg.merge_size);
    const int prev_pos = cfg.pos_emb_size;
    cfg.pos_emb_size = gguf_int(file, k_pfx, "pos_emb_size", cfg.pos_emb_size);
    if (cfg.pos_emb_size != prev_pos) cfg.window_patches = cfg.pos_emb_size;
    cfg.window_patches = gguf_int(file, k_pfx, "window_size", cfg.window_patches);
    cfg.max_tokens = gguf_int(file, k_pfx, "max_tokens", cfg.max_tokens);
    cfg.adapter_dim = gguf_int(file, k_pfx, "adapter_dim", cfg.adapter_dim);
    cfg.rope_theta = gguf_float(file, k_pfx, "rope.freq_base", cfg.rope_theta);
    cfg.norm_eps = gguf_float(file, k_pfx, "attention.layer_norm_epsilon", cfg.norm_eps);
}

bool try_apply_vision_config_json(const std::filesystem::path& path, VisionConfig& cfg) {
    if (path.empty()) return false;
    const std::filesystem::path resolved = weights::checkpoint::try_resolve_model_path(path);
    const std::filesystem::path probe_path = resolved.empty() ? path : resolved;
    const auto cfg_text = weights::checkpoint::read_optional_meta_text(probe_path, "config.json");
    if (!cfg_text.has_value()) return false;
    const nlohmann::json root = parse::json_checked<nlohmann::json>(*cfg_text);
    if (const auto it = root.find("vision_config"); it != root.end() && it->is_object()) {
        apply_vision_json(*it, cfg);
        return true;
    }
    return false;
}

}  // namespace

VisionConfig parse_vision_config(const weights::checkpoint::Bundle& bundle,
                                 const std::filesystem::path& model_path) {
    VisionConfig cfg{};
    if (!try_apply_vision_config_json(bundle.path(), cfg)) {
        (void)try_apply_vision_config_json(model_path, cfg);
    }
    if (const weights::gguf::File* gf = bundle.gguf(); gf != nullptr) {
        apply_vision_gguf(*gf, cfg);
    }
    return cfg;
}

VisionConfig parse_vision_config(const std::filesystem::path& vision_path,
                                 const std::filesystem::path& model_path) {
    VisionConfig cfg{};
    if (!try_apply_vision_config_json(vision_path, cfg)) {
        (void)try_apply_vision_config_json(model_path, cfg);
    }
    if (!vision_path.empty()) {
        const std::filesystem::path resolved = weights::checkpoint::try_resolve_model_path(vision_path);
        const std::filesystem::path probe_path = resolved.empty() ? vision_path : resolved;
        if (auto pg = weights::checkpoint::open_gguf_meta(probe_path)) {
            apply_vision_gguf(*pg->gguf, cfg);
        }
    }
    return cfg;
}

static vision::Layout probe_vision(const weights::checkpoint::Bundle& bundle,
                                        const FootprintProbeInput& in) {
    if (!vision::find_first(bundle, {"model.vision_tower.patch_embedder.position_embedding_table.weight",
                                          "vision_tower.patch_embedder.position_embedding_table.weight",
                                          "v.position_embd.weight"})) return {};
    const VisionConfig cfg = parse_vision_config(bundle, in.model_path);
    for (const char* stem : {"model.vision_projection", "vision_projection", "mm.2"}) {
        const auto packed = weights::probe_nvfp4_dense(bundle, stem);
        const auto name = packed ? packed->weight : std::string(stem) + ".weight";
        const int cols = packed ? cfg.adapter_dim / 2 : cfg.adapter_dim;
        if (vision::has_projection(bundle, {name}, in.config.hidden, cols)) {
            return plan_vision_weights(bundle, cfg, in.config.hidden).layout.footprint();
        }
    }
    return {};
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::muse_glimmer,
        .name = "muse_glimmer",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &compute_footprint,
        .warm_graph_profile = &warm_graph_profile,
        .matches_json = nullptr,
        .default_sampling = &default_sampling,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = spec::Kind::none,
                .default_drafter_requires_mtp = false,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(spec::Kind::none, spec::Kind::dflash2, spec::Kind::suffix,
                                 spec::Kind::hybrid),
                .supports_peer_vram_experts = false,
                .supports_ablation = true,
                .supports_vision_resident = true,
                .max_verify_nodes = k_max_tree_nodes,
                .batch = {.max_slots = 32, .recommended_max_slots = 32,
                          .checkpoint_slots = 16, .max_spec_verify_rows = 128},
            },
        .drafter_for_path = &models::dflash2_drafter_for_path,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::muse_glimmer
