#include "models/muse_glimmer/vision_layout.h"

#include "models/common/weight_layout.h"

namespace seppia::models::muse_glimmer {
namespace {

std::string strip_weight_tail(std::string_view name) {
    if (name.ends_with(".weight")) return std::string(name.substr(0, name.size() - 7u));
    if (name.ends_with(".weight_packed")) return std::string(name.substr(0, name.size() - 14u));
    return std::string(name);
}

ResolvedLinear inspect_linear(const checkpoint::Bundle& b,
                              std::initializer_list<std::string_view> weight_candidates,
                              std::initializer_list<std::string_view> bias_candidates, int rows,
                              int cols) {
    ResolvedLinear r{};
    r.rows = rows;
    r.cols = cols;

    const checkpoint::TensorInfo* bias_ti = vision_host::find_first(b, bias_candidates);
    if (bias_ti != nullptr) {
        r.bias_name = bias_ti->name;
        r.has_bias = true;
        r.bias_bytes = static_cast<std::size_t>(rows) * sizeof(uint16_t);
    }

    const auto* w_ti = vision_host::find_first(b, weight_candidates);
    for (const auto name : weight_candidates) {
        if (w_ti && w_ti->name != name) continue;
        if (const auto nv = model::detect_nvfp4_dense(b, strip_weight_tail(name))) {
            r.weight_name = nv->weight;
            r.scale_name = nv->weight_scale;
            r.scale2_name = nv->weight_global_scale;
            r.format = weights::DenseFormat::nvfp4;
            r.invert_global = nv->invert_global;
            r.data_bytes = vision_host::product(rows, cols / 2);
            r.scales_bytes = vision_host::product(rows, cols / 16);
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
            const checkpoint::TensorInfo* sc_ti = b.find(s_inv);
            if (sc_ti != nullptr && weights::is_e8m0_scale_storage(sc_ti->storage) &&
                (cols % 32) == 0 &&
                sc_ti->bytes ==
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32)) {
                r.scale_name = s_inv;
                r.format = weights::DenseFormat::mxfp8;
                r.is_mxfp8 = true;
                r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                r.scales_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
                return r;
            }
        }
    }

    if (!weights::is_float_storage(w_ti->storage)) {
        const auto fmt_opt = model::storage_to_dense(w_ti->storage);
        SEPPIA_CHECK(fmt_opt.has_value(),
                     "muse_glimmer::vision: unsupported quantized tensor " + w_ti->name);
        r.format = *fmt_opt;
        if (r.format == weights::DenseFormat::q8_0) {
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

    r.format = weights::DenseFormat::bf16;
    r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    return r;
}

VisionLinearSlot plan_linear_slot(Bump& b, const ResolvedLinear& r) {
    VisionLinearSlot slot{};
    slot.rows = r.rows;
    slot.cols = r.cols;
    slot.format = r.format;
    slot.data_off = vision_host::alloc_off(b, r.data_bytes);
    if (r.scales_bytes > 0) {
        slot.scales_off = vision_host::alloc_off(b, r.scales_bytes);
        slot.has_scales = true;
    }
    if (r.has_bias) {
        slot.bias_off = vision_host::alloc_off(b, r.bias_bytes);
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
    slot.data_off = vision_host::alloc_off(b, vision_host::sum(q.data_bytes, vision_host::sum(k.data_bytes, v.data_bytes)));
    if (q.scales_bytes > 0) {
        slot.scales_off =
            vision_host::alloc_off(b, vision_host::sum(q.scales_bytes, vision_host::sum(k.scales_bytes, v.scales_bytes)));
        slot.has_scales = true;
    }
    if (q.has_bias) {
        slot.bias_off = vision_host::alloc_off(b, vision_host::sum(q.bias_bytes, vision_host::sum(k.bias_bytes, v.bias_bytes)));
        slot.has_bias = true;
    }
    return slot;
}

bool can_fuse_qkv(const ResolvedLinear& q, const ResolvedLinear& k,
                  const ResolvedLinear& v) noexcept {
    return q.format == k.format && k.format == v.format &&
           q.format != weights::DenseFormat::nvfp4 && q.has_bias == k.has_bias &&
           k.has_bias == v.has_bias && q.data_bytes == k.data_bytes &&
           k.data_bytes == v.data_bytes && q.scales_bytes == k.scales_bytes &&
           k.scales_bytes == v.scales_bytes && q.bias_bytes == k.bias_bytes &&
           k.bias_bytes == v.bias_bytes;
}

}  // namespace

VisionWeightPlan plan_vision_weights(const checkpoint::Bundle& bundle, const VisionConfig& cfg,
                                     int llm_hidden) {
    if (cfg.num_layers <= 0 || cfg.hidden <= 0 || cfg.inter_size <= 0 ||
        cfg.adapter_dim <= 0 || llm_hidden <= 0 || cfg.hidden > std::numeric_limits<int>::max() / 3 ||
        cfg.merge_size != 2 || cfg.max_tokens <= 0) {
        throw std::invalid_argument("muse_glimmer: invalid vision geometry");
    }
    VisionWeightPlan out{};
    const int d = cfg.hidden;
    const int inter = cfg.inter_size;
    const int patch_in = vision_host::area(cfg.patch_size, cfg.patch_size, 3);
    const int pos_entries = vision_host::area(cfg.pos_emb_size, cfg.pos_emb_size);
    const int merge_in = vision_host::area(cfg.merge_size, cfg.merge_size, d);
    (void)vision_host::area(patch_in, cfg.merge_size, cfg.merge_size);
    const int adapter_d = cfg.adapter_dim;

    Bump pro_b;
    out.layout.patch_w.rows = d;
    out.layout.patch_w.cols = patch_in;
    out.layout.patch_w.format = weights::DenseFormat::bf16;
    out.layout.patch_w.data_off = vision_host::alloc_off(
        pro_b, static_cast<std::size_t>(d) * static_cast<std::size_t>(patch_in) * sizeof(uint16_t));
    out.layout.pos_table_off = vision_host::alloc_off(
        pro_b,
        static_cast<std::size_t>(pos_entries) * static_cast<std::size_t>(d) * sizeof(uint16_t));
    out.layout.ln_pre_w_off = vision_host::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.ln_pre_b_off = vision_host::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.format = gpu::VisionFormat::auto_pick;
    out.layout.prologue_bytes = pro_b.used_bytes();

    out.plans.resize(static_cast<std::size_t>(cfg.num_layers));
    out.layout.layers.resize(static_cast<std::size_t>(cfg.num_layers));
    out.layout.layer_stride_bytes = 0;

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
        ld.ln1_w = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln1_b = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_w = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_b = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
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
        out.layout.layer_stride_bytes = std::max(out.layout.layer_stride_bytes, ld.layer_bytes);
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
    out.layout.ln_post_w_off = vision_host::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.ln_post_b_off = vision_host::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    out.layout.adapter_fc1 = plan_linear_slot(ep_b, out.ep_fc1);
    out.layout.adapter_fc2 = plan_linear_slot(ep_b, out.ep_fc2);
    out.layout.vision_proj = plan_linear_slot(ep_b, out.ep_proj);
    out.layout.epilogue_bytes = ep_b.used_bytes();
    out.layout.finalize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        out.layout.layers[static_cast<std::size_t>(l)].layer_off =
            vision_host::sum(out.layout.layers_off, vision_host::product(l, out.layout.layer_stride_bytes));
    }

    return out;
}

}  // namespace seppia::models::muse_glimmer
