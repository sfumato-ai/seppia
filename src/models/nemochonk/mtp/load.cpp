#include "models/nemochonk/mtp.h"
#include "core/bump.h"
#include "core/perf.h"
#include "seppia/vram.h"
#include <cuda_bf16.h>
#include <algorithm>

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "models/common/exl3_load.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/spill/host.h"
#include "models/common/stage.h"
#include "models/common/weight_layout.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

std::string read_small_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

const checkpoint::TensorInfo* find_any(const checkpoint::Bundle& b,
                                       std::initializer_list<std::string> candidates) noexcept {
    for (const std::string& c : candidates) {
        if (const auto* ti = b.find(c); ti != nullptr) return ti;
    }
    return nullptr;
}

std::vector<float> load_f32_vec(const checkpoint::Bundle& b, const checkpoint::TensorInfo& ti,
                                std::size_t expected) {
    SEPPIA_CHECK(tensor_numel(ti) == expected, "nemochonk::mtp: numel mismatch for " + ti.name);
    return model::read_tensor_f32(b, ti);
}

float* upload_f32(cuda::Heap& heap, const checkpoint::Bundle& b, const checkpoint::TensorInfo& ti,
                  std::size_t expected, Stream stream) {
    const auto vals = load_f32_vec(b, ti, expected);
    const std::size_t bytes = vals.size() * sizeof(float);
    auto* dst = static_cast<float*>(heap.alloc(bytes, k_align));
    CUDA_CHECK(cudaMemcpyAsync(dst, vals.data(), bytes, cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
    return dst;
}

weights::Dense upload_dense_bf16_or_raw(cuda::Heap& heap, const checkpoint::Bundle& b,
                                        const checkpoint::TensorInfo& ti, int rows, int cols,
                                        cuda::Uploader& uploader, Stream stream) {
    weights::Dense d{};
    d.rows = rows;
    d.cols = cols;
    d.layout = weights::DenseLayout::row_major;

    const auto fmt = model::storage_to_dense(ti.storage);
    if (fmt.has_value() && *fmt != weights::DenseFormat::bf16) {
        if (*fmt == weights::DenseFormat::q8_0) {
            const std::size_t elems = checked_mul_bytes(
                static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), "mtp q8_0 elems");
            const std::size_t n_blk = elems / 32u;
            SEPPIA_CHECK(ti.bytes == n_blk * 34u,
                         "nemochonk::mtp: q8_0 byte size mismatch for " + ti.name);
            void* qs_dst = heap.alloc(elems, k_align);
            void* ds_dst = heap.alloc(n_blk * sizeof(uint16_t), k_align);
            std::vector<std::byte> host_raw;
            checkpoint::TensorInfo part_ti = ti;
            if (part_ti.mapped == nullptr && part_ti.data == nullptr) {
                host_raw.resize(ti.bytes);
                b.read_bytes(ti.name, host_raw.data(), host_raw.size());
                part_ti.data = host_raw.data();
            }
            const model::TensorUploadPart part{&part_ti, rows};
            model::upload_split_q8_0_chunked(
                std::span<const model::TensorUploadPart>(&part, 1), rows, cols, qs_dst, ds_dst,
                uploader, stream);
            d.format = weights::DenseFormat::q8_0;
            d.data = qs_dst;
            d.scales = ds_dst;
            return d;
        }
        std::vector<std::byte> raw(ti.bytes);
        b.read_bytes(ti.name, raw.data(), raw.size());
        d.format = *fmt;
        void* dst = heap.alloc(raw.size(), k_align);
        CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
        d.data = dst;
        return d;
    }

    const std::size_t n =
        checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), "mtp");
    std::vector<uint16_t> bf16(n);
    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(ti.bytes == n * sizeof(uint16_t),
                     "nemochonk::mtp: bf16 byte size mismatch for " + ti.name);
        b.read_bytes(ti.name, bf16.data(), n * sizeof(uint16_t));
    } else {
        SEPPIA_CHECK(tensor_numel(ti) == n, "nemochonk::mtp: dense numel mismatch for " + ti.name);
        const std::vector<float> tmp = model::read_tensor_f32(b, ti);
        for (std::size_t i = 0; i < n; ++i) bf16[i] = seppia::f32_to_bf16(tmp[i]);
    }
    d.format = weights::DenseFormat::bf16;
    void* dst = heap.alloc(n * sizeof(uint16_t), k_align);
    CUDA_CHECK(cudaMemcpyAsync(dst, bf16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice,
                               stream));
    cuda::sync_setup(stream);
    d.data = dst;
    return d;
}

bool can_pack_mtp_dense_body(const weights::Dense& src) noexcept {
    if (src.data == nullptr || src.rows < 256 || src.cols < 256) return false;
    if ((src.rows % 16) != 0 || (src.cols % 128) != 0) return false;
    if (src.layout != weights::DenseLayout::row_major || src.row_map != nullptr) return false;
    switch (src.format) {
        case weights::DenseFormat::bf16:
        case weights::DenseFormat::mxfp8:
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::q8_0:
            return true;
        default:
            return false;
    }
}

bool storage_packable_mtp_body(weights::Storage st) noexcept {
    return weights::is_float_storage(st) || st == weights::Storage::fp8_e4m3 ||
           st == weights::Storage::q8_0;
}

std::optional<weights::Dense> pack_mtp_body_dense(const NemochonkRuntime& rt, cuda::Heap& dst_heap,
                                                  const weights::Dense& src, Stream stream) {
    if (!can_pack_mtp_dense_body(src)) return std::nullopt;
    if (rt.facts().has_block_scaled_mma) {
        const std::size_t elems = static_cast<std::size_t>(src.rows) *
                                  static_cast<std::size_t>(src.cols);
        cuda::DeviceBuffer bf16_tmp;
        const void* bf16_ptr = src.data;
        if (src.format != weights::DenseFormat::bf16) {
            bf16_tmp = cuda::DeviceBuffer(elems * sizeof(uint16_t));
            kernels::dense::dequant_rows(src, static_cast<__nv_bfloat16*>(bf16_tmp.data()), stream);
            bf16_ptr = bf16_tmp.data();
        }
        auto* codes = static_cast<uint8_t*>(dst_heap.alloc(elems / 2u, k_align));
        auto* scales = static_cast<uint8_t*>(dst_heap.alloc(elems / 16u, k_align));
        float global_scale = 1.0f;
        kernels_nc::pack_bf16_to_nvfp4(bf16_ptr, src.rows, src.cols, codes, scales, &global_scale,
                                       stream);
        cuda::sync_setup(stream);
        weights::Dense out{};
        out.data = codes;
        out.scales = scales;
        out.rows = src.rows;
        out.cols = src.cols;
        out.group_elems = 0;
        out.global_scale = global_scale;
        out.format = weights::DenseFormat::nvfp4;
        out.layout = weights::DenseLayout::row_major;
        return out;
    }
    if (rt.facts().cc_major >= 8) {
        const std::size_t s8tc_bytes =
            kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q4_0, src.rows, src.cols);
        if (s8tc_bytes > 0) {
            void* dst = dst_heap.alloc(s8tc_bytes, k_align);
            kernels::dense::pack_dense_to_q4_0_s8tc_chunked(src, dst, stream);
            kernels::dense::q8_1_prewarm_scratch(stream);
            weights::Dense out{};
            out.data = dst;
            out.rows = src.rows;
            out.cols = src.cols;
            out.format = weights::DenseFormat::q4_0;
            out.layout = weights::DenseLayout::s8tc_16x32;
            return out;
        }
    }
    return std::nullopt;
}

void parse_mtp_json_override(const std::filesystem::path& path, MtpConfig& cfg) {
    const std::filesystem::path dir =
        std::filesystem::is_directory(path) ? path : path.parent_path();
    for (const char* fname : {"params.json", "config.json"}) {
        const std::filesystem::path jp = dir / fname;
        if (!std::filesystem::exists(jp)) continue;
        const std::string text = read_small_file(jp);
        if (text.empty()) continue;
        try {
            const nlohmann::json root = nlohmann::json::parse(text);
            const nlohmann::json* m = nullptr;
            if (root.contains("mtp") && root["mtp"].is_object()) {
                m = &root["mtp"];
            } else if (root.contains("text_config") && root["text_config"].is_object() &&
                       root["text_config"].contains("mtp") &&
                       root["text_config"]["mtp"].is_object()) {
                m = &root["text_config"]["mtp"];
            }
            if (m == nullptr) continue;
            cfg.enabled = true;
            if (m->contains("n_layers") && (*m)["n_layers"].is_number_integer()) {
                cfg.n_layers = (*m)["n_layers"].get<int>();
            }
            if (m->contains("depth") && (*m)["depth"].is_number_integer()) {
                cfg.depth = (*m)["depth"].get<int>();
            }
            if (m->contains("is_moe") && (*m)["is_moe"].is_boolean()) {
                cfg.is_moe = (*m)["is_moe"].get<bool>();
            }
            if (m->contains("shortcut_moe") && (*m)["shortcut_moe"].is_boolean()) {
                cfg.shortcut_moe = (*m)["shortcut_moe"].get<bool>();
            }
            if (m->contains("index_share_for_mtp_iteration") &&
                (*m)["index_share_for_mtp_iteration"].is_boolean()) {
                cfg.index_share_for_mtp_iteration =
                    (*m)["index_share_for_mtp_iteration"].get<bool>();
            }
            if (m->contains("norm_strategy") && (*m)["norm_strategy"].is_string()) {
                cfg.norm_strategy = ((*m)["norm_strategy"].get<std::string>() == "eagle")
                                        ? MtpNormStrategy::eagle
                                        : MtpNormStrategy::megatron;
            }
            if (m->contains("dsa_heads") && (*m)["dsa_heads"].is_number_integer()) {
                cfg.dsa_heads = (*m)["dsa_heads"].get<int>();
            }
            return;
        } catch (...) {
        }
    }
}

}  // namespace

std::unique_ptr<MtpWeights> load_mtp_weights(const NemochonkRuntime& rt,
                                             const draft::Settings& settings, Stream stream) {
    const ArchConfig& arch = rt.arch();
    const ModelConfig& m = rt.config();
    auto w = std::make_unique<MtpWeights>();
    w->cfg = arch.mtp;
    w->cfg.enabled = true;

    std::unique_ptr<checkpoint::Bundle> bundle;
    if (settings.weights_path.has_value() && !settings.weights_path->empty()) {
        parse_mtp_json_override(*settings.weights_path, w->cfg);
        bundle = std::make_unique<checkpoint::Bundle>(*settings.weights_path);
    } else {
        bundle = std::make_unique<checkpoint::Bundle>(rt.runtime_cfg().model_path,
                                                      rt.runtime_cfg().extra_weights);
    }

    SEPPIA_CHECK(w->cfg.n_layers == 1, "nemochonk::mtp: n_layers must be 1");
    SEPPIA_CHECK(!w->cfg.index_share_for_mtp_iteration,
                 "nemochonk::mtp: index_share_for_mtp_iteration=true is unsupported");

    for (std::string_view nm : bundle->names()) {
        if (!w->cfg.shortcut_moe &&
            (nm.find("shortcut_moe") != std::string_view::npos ||
             nm.find("ffn_pre_exp_norm") != std::string_view::npos)) {
            if (nm.starts_with("mtp.") || nm.starts_with("language_model.mtp.") ||
                nm.starts_with("model.mtp.") ||
                (settings.weights_path.has_value() && !settings.weights_path->empty())) {
                throw std::invalid_argument(
                    "nemochonk::mtp: unexpected shortcut_moe tensor when shortcut_moe=false: " +
                    std::string(nm));
            }
        }
    }

    std::unordered_map<std::string, std::string> canon_to_raw;
    for (std::string_view raw : bundle->names()) {
        if (const auto mapped = map_safetensors_key(raw, arch.schedule);
            mapped.has_value() && !mapped->is_ignored && !mapped->canonical.empty()) {
            canon_to_raw.emplace(mapped->canonical, std::string(raw));
        }
    }
    auto find_canon_or = [&](std::string_view canon,
                             std::initializer_list<std::string> fallbacks) -> const checkpoint::TensorInfo* {
        if (const auto it = canon_to_raw.find(std::string(canon)); it != canon_to_raw.end()) {
            if (const auto* ti = bundle->find(it->second)) return ti;
        }
        return find_any(*bundle, fallbacks);
    };

    cuda::Uploader uploader(std::size_t{32} << 20);
    auto load_dense_into = [&](cuda::Heap& dst_heap, std::string_view canon,
                               std::initializer_list<std::string> fallbacks, int rows,
                               int cols) -> weights::Dense {
        if (const auto* ti = find_canon_or(canon, fallbacks); ti != nullptr) {
            return upload_dense_bf16_or_raw(dst_heap, *bundle, *ti, rows, cols, uploader, stream);
        }
        if (canon.ends_with(".weight")) {
            const std::string t_key =
                std::string(canon.substr(0, canon.size() - 7)) + ".trellis";
            if (const auto it = canon_to_raw.find(t_key); it != canon_to_raw.end()) {
                const std::string& raw = it->second;
                if (raw.ends_with(".trellis")) {
                    const std::string stem = raw.substr(0, raw.size() - 8);
                    auto alloc_dst = [&](std::size_t bytes) -> void* {
                        return dst_heap.alloc(bytes, k_align);
                    };
                    return model::exl3_load_dense(*bundle, uploader, alloc_dst, stream, stem, rows,
                                                  cols);
                }
            }
        }
        throw std::invalid_argument("nemochonk::mtp: missing dense tensor " + std::string(canon));
    };
    const bool quantize_body =
        !(settings.weight_format_explicit && settings.weight_format == weights::DenseFormat::bf16);
    auto alloc_gpu = [&](std::size_t bytes) -> void* { return w->heap.alloc(bytes, k_align); };
    auto load_dense_or_exl3 = [&](std::string_view canon,
                                  std::initializer_list<std::string> fallbacks, int rows,
                                  int cols) -> weights::Dense {
        if (quantize_body && (cols % 32) == 0 && cols > 0 && rows > 0) {
            if (const auto* ti = find_canon_or(canon, fallbacks);
                ti != nullptr && storage_packable_mtp_body(ti->storage)) {
                cuda::Heap raw_tmp = cuda::Heap::make_fallback();
                const weights::Dense raw = load_dense_into(raw_tmp, canon, fallbacks, rows, cols);
                if (auto packed = pack_mtp_body_dense(rt, w->heap, raw, stream);
                    packed.has_value()) {
                    return *packed;
                }
            }
        }
        return load_dense_into(w->heap, canon, fallbacks, rows, cols);
    };

    const int blk_idx = arch.schedule.num_blocks();
    const std::string bp = "blk." + std::to_string(blk_idx) + ".";
    const std::string mp = "mtp.";
    const std::string ml = "mtp.layers.0.";
    const std::string lml = "language_model.mtp.layers.0.";

    if (w->cfg.norm_strategy == MtpNormStrategy::megatron) {
        const auto* enorm_ti = find_canon_or(
            "mtp.enorm.weight",
            {bp + "nextn.enorm.weight", mp + "enorm.weight", "language_model.mtp.enorm.weight",
             ml + "enorm.weight", lml + "enorm.weight", bp + "enorm.weight"});
        SEPPIA_CHECK(enorm_ti != nullptr, "nemochonk::mtp: missing enorm.weight for megatron mode");
        w->enorm =
            upload_f32(w->heap, *bundle, *enorm_ti, static_cast<std::size_t>(m.hidden), stream);

        const auto* hnorm_ti = find_canon_or(
            "mtp.hnorm.weight",
            {bp + "nextn.hnorm.weight", mp + "hnorm.weight", "language_model.mtp.hnorm.weight",
             ml + "hnorm.weight", lml + "hnorm.weight", bp + "hnorm.weight"});
        SEPPIA_CHECK(hnorm_ti != nullptr, "nemochonk::mtp: missing hnorm.weight for megatron mode");
        w->hnorm =
            upload_f32(w->heap, *bundle, *hnorm_ti, static_cast<std::size_t>(m.hidden), stream);
    }

    w->eh_proj = load_dense_or_exl3(
        "mtp.eh_proj.weight",
        {bp + "nextn.eh_proj.weight", mp + "eh_proj.weight", "language_model.mtp.eh_proj.weight",
         ml + "eh_proj.weight", lml + "eh_proj.weight", bp + "eh_proj.weight"},
        m.hidden, 2 * m.hidden);

    const auto* anorm_ti = find_canon_or(
        "mtp.blk.0.attn_norm.weight",
        {bp + "attn_norm.weight", ml + "attention_norm.weight",
         lml + "attention_norm.weight", mp + "attn_norm.weight"});
    SEPPIA_CHECK(anorm_ti != nullptr, "nemochonk::mtp: missing attn_norm.weight");
    w->attn_norm =
        upload_f32(w->heap, *bundle, *anorm_ti, static_cast<std::size_t>(m.hidden), stream);

    cuda::Heap dsa_tmp_heap = cuda::Heap::make_fallback();
    std::vector<std::pair<weights::Dense, bool>> dsa_projs;
    std::vector<std::vector<uint8_t>> dsa_scales;
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_q.weight",
                        {bp + "attn_q.weight", ml + "attention.wq.weight",
                         lml + "attention.wq.weight", mp + "attn_q.weight"},
                        m.q_heads * m.head_dim, m.hidden),
        false);
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_k.weight",
                        {bp + "attn_k.weight", ml + "attention.wk.weight",
                         lml + "attention.wk.weight", mp + "attn_k.weight"},
                        m.kv_heads * m.head_dim, m.hidden),
        false);
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_v.weight",
                        {bp + "attn_v.weight", ml + "attention.wv.weight",
                         lml + "attention.wv.weight", mp + "attn_v.weight"},
                        m.kv_heads * m.head_dim, m.hidden),
        false);

    const auto* idx_k_ti = find_canon_or(
        "mtp.blk.0.indexer.attn_k.weight",
        {bp + "indexer.attn_k.weight", ml + "attention.indexer.wk.weight",
         lml + "attention.indexer.wk.weight"});
    const auto* idx_p_ti = find_canon_or(
        "mtp.blk.0.indexer.proj.weight",
        {bp + "indexer.proj.weight", ml + "attention.indexer.weights_proj.weight",
         lml + "attention.indexer.weights_proj.weight"});
    const auto* idx_qb_ti = find_canon_or(
        "mtp.blk.0.indexer.attn_q_b.weight",
        {bp + "indexer.attn_q_b.weight", ml + "attention.indexer.wq_b.weight",
         lml + "attention.indexer.wq_b.weight"});
    if (idx_k_ti != nullptr && idx_p_ti != nullptr && idx_qb_ti != nullptr) {
        w->has_indexer = true;
        const int idx_h = w->cfg.dsa_heads > 0 ? w->cfg.dsa_heads : m.indexer_q_heads;
        const int idx_d = w->cfg.dsa_head_dim > 0 ? w->cfg.dsa_head_dim : m.indexer_head_dim;
        dsa_projs.emplace_back(
            upload_dense_bf16_or_raw(dsa_tmp_heap, *bundle, *idx_k_ti, idx_d, m.hidden, uploader,
                                     stream),
            false);
        dsa_projs.emplace_back(
            upload_dense_bf16_or_raw(dsa_tmp_heap, *bundle, *idx_p_ti, idx_h, m.hidden, uploader,
                                     stream),
            false);
        w->dsa.idx_wq_b = upload_dense_bf16_or_raw(w->heap, *bundle, *idx_qb_ti, idx_h * idx_d,
                                                   m.hidden, uploader, stream);

        const auto* iqn_w = find_canon_or(
            "mtp.blk.0.indexer.q_norm.weight",
            {bp + "indexer.q_norm.weight", ml + "attention.indexer.q_norm.weight",
             lml + "attention.indexer.q_norm.weight"});
        const auto* iqn_b = find_canon_or(
            "mtp.blk.0.indexer.q_norm.bias",
            {bp + "indexer.q_norm.bias", ml + "attention.indexer.q_norm.bias",
             lml + "attention.indexer.q_norm.bias"});
        const auto* ikn_w = find_canon_or(
            "mtp.blk.0.indexer.k_norm.weight",
            {bp + "indexer.k_norm.weight", ml + "attention.indexer.k_norm.weight",
             lml + "attention.indexer.k_norm.weight"});
        const auto* ikn_b = find_canon_or(
            "mtp.blk.0.indexer.k_norm.bias",
            {bp + "indexer.k_norm.bias", ml + "attention.indexer.k_norm.bias",
             lml + "attention.indexer.k_norm.bias"});
        SEPPIA_CHECK(iqn_w && iqn_b && ikn_w && ikn_b, "nemochonk::mtp: missing indexer norm weights");
        w->dsa.idx_q_norm_w =
            upload_f32(w->heap, *bundle, *iqn_w, static_cast<std::size_t>(m.hidden), stream);
        w->dsa.idx_q_norm_b =
            upload_f32(w->heap, *bundle, *iqn_b, static_cast<std::size_t>(m.hidden), stream);
        w->dsa.idx_k_norm_w =
            upload_f32(w->heap, *bundle, *ikn_w, static_cast<std::size_t>(idx_d), stream);
        w->dsa.idx_k_norm_b =
            upload_f32(w->heap, *bundle, *ikn_b, static_cast<std::size_t>(idx_d), stream);
    }

    dsa_scales.resize(dsa_projs.size());
    if (quantize_body) {
        cuda::Heap stacked_tmp = cuda::Heap::make_fallback();
        w->dsa.in_proj = build_stacked_proj_group(stacked_tmp, dsa_projs, dsa_scales, stream);
        cuda::sync_setup(stream);
        for (std::size_t r = 0; r < w->dsa.in_proj.runs.size(); ++r) {
            weights::Dense& run = w->dsa.in_proj.runs[r];
            if (auto packed = pack_mtp_body_dense(rt, w->heap, run, stream); packed.has_value()) {
                run = *packed;
            } else {
                std::vector<std::pair<weights::Dense, bool>> single{{run, true}};
                std::vector<std::vector<uint8_t>> no_scales(1);
                StackedProjGroup cp = build_stacked_proj_group(w->heap, single, no_scales, stream);
                run = cp.runs[0];
            }
        }
        cuda::sync_setup(stream);
    } else {
        w->dsa.in_proj = build_stacked_proj_group(w->heap, dsa_projs, dsa_scales, stream);
        cuda::sync_setup(stream);
    }
    w->dsa.wo = load_dense_or_exl3("mtp.blk.0.attn_output.weight",
                                   {bp + "attn_output.weight", ml + "attention.wo.weight",
                                    lml + "attention.wo.weight", mp + "attn_output.weight"},
                                   m.hidden, m.q_heads * m.head_dim);

    const auto* fnorm_ti = find_canon_or(
        "mtp.blk.0.ffn_norm.weight",
        {bp + "ffn_norm.weight", ml + "ffn_norm.weight", lml + "ffn_norm.weight",
         mp + "ffn_norm.weight"});
    SEPPIA_CHECK(fnorm_ti != nullptr, "nemochonk::mtp: missing ffn_norm.weight");
    w->ffn_norm =
        upload_f32(w->heap, *bundle, *fnorm_ti, static_cast<std::size_t>(m.hidden), stream);

    const auto* router_ti = find_canon_or(
        "mtp.blk.0.ffn_gate_inp.weight",
        {bp + "ffn_gate_inp.weight", ml + "feed_forward.gate.weight",
         lml + "feed_forward.gate.weight"});
    w->cfg.is_moe = (router_ti != nullptr);

    if (w->cfg.is_moe) {
        if (w->cfg.shortcut_moe) {
            const auto* pre_ti = find_canon_or(
                "mtp.blk.0.ffn_pre_exp_norm.weight",
                {bp + "ffn_pre_exp_norm.weight", ml + "shortcut_moe_pre_norm.weight",
                 lml + "shortcut_moe_pre_norm.weight"});
            if (pre_ti != nullptr) {
                w->ffn_pre_exp_norm = upload_f32(w->heap, *bundle, *pre_ti,
                                                 static_cast<std::size_t>(m.hidden), stream);
            }
        }
        const weights::Dense rw = upload_dense_bf16_or_raw(w->heap, *bundle, *router_ti, m.experts,
                                                           m.hidden, uploader, stream);
        SEPPIA_CHECK(rw.format == weights::DenseFormat::bf16,
                     "nemochonk::mtp: router weight must be BF16");
        w->moe.router_w = static_cast<const __nv_bfloat16*>(rw.data);

        const auto* rbias_ti = find_canon_or(
            "mtp.blk.0.exp_probs_b.bias",
            {bp + "exp_probs_b.bias", ml + "feed_forward.e_score_correction_bias",
             lml + "feed_forward.e_score_correction_bias"});
        if (rbias_ti != nullptr) {
            w->moe.router_bias =
                upload_f32(w->heap, *bundle, *rbias_ti, static_cast<std::size_t>(m.experts), stream);
        }

        const auto* rnorm_ti = find_canon_or(
            "mtp.blk.0.ffn_routed_norm.weight",
            {bp + "ffn_routed_norm.weight", ml + "feed_forward.routed_norm.weight",
             lml + "feed_forward.routed_norm.weight"});
        SEPPIA_CHECK(rnorm_ti != nullptr, "nemochonk::mtp: missing ffn_routed_norm.weight");
        w->moe.latent_down = load_dense_or_exl3(
            "mtp.blk.0.ffn_latent_down.weight",
            {bp + "ffn_latent_down.weight", ml + "feed_forward.fc1_latent_proj.weight",
             lml + "feed_forward.fc1_latent_proj.weight"},
            arch.moe_latent_dim, m.hidden);
        w->moe.latent_up = load_dense_or_exl3(
            "mtp.blk.0.ffn_latent_up.weight",
            {bp + "ffn_latent_up.weight", ml + "feed_forward.fc2_latent_proj.weight",
             lml + "feed_forward.fc2_latent_proj.weight"},
            m.hidden, arch.moe_latent_dim);
        w->moe.routed_norm = upload_f32(w->heap, *bundle, *rnorm_ti,
                                        static_cast<std::size_t>(arch.moe_latent_dim), stream);
        w->moe.shared_w1 = load_dense_or_exl3(
            "mtp.blk.0.ffn_up_shexp.weight",
            {bp + "ffn_up_shexp.weight", ml + "feed_forward.shared_experts.w1.weight",
             lml + "feed_forward.shared_experts.w1.weight"},
            arch.moe_inter_size, m.hidden);
        w->moe.shared_w2 = load_dense_or_exl3(
            "mtp.blk.0.ffn_down_shexp.weight",
            {bp + "ffn_down_shexp.weight", ml + "feed_forward.shared_experts.w2.weight",
             lml + "feed_forward.shared_experts.w2.weight"},
            m.hidden, arch.moe_inter_size);

        const auto* eu_ti = find_any(
            *bundle, {bp + "ffn_up_exps.weight", ml + "feed_forward.experts.w1.weight",
                      lml + "feed_forward.experts.w1.weight"});
        const auto* ed_ti = find_any(
            *bundle, {bp + "ffn_down_exps.weight", ml + "feed_forward.experts.w2.weight",
                      lml + "feed_forward.experts.w2.weight"});
        const bool has_explicit_path =
            settings.weights_path.has_value() && !settings.weights_path->empty();
        const bool source_matches =
            has_explicit_path
                ? (!rt.weights().mtp_spill_source_path.empty() &&
                   same_checkpoint_path(*settings.weights_path, rt.weights().mtp_spill_source_path))
                : rt.weights().mtp_spill_source_path.empty();
        const bool use_tiered_mtp_spill =
            rt.weights().mtp_spill_index >= 0 && rt.weights().spill_moe != nullptr && source_matches;
        if (use_tiered_mtp_spill) {
            w->moe.experts = rt.weights().spill_moe->layer_gpu_view(rt.weights().mtp_spill_index);
            w->moe.spill_index = rt.weights().mtp_spill_index;
        } else if (eu_ti != nullptr && ed_ti != nullptr) {
            std::vector<std::byte> raw_u(eu_ti->bytes);
            bundle->read_bytes(eu_ti->name, raw_u.data(), raw_u.size());
            void* dev_u = w->heap.alloc(raw_u.size(), k_align);
            CUDA_CHECK(cudaMemcpyAsync(dev_u, raw_u.data(), raw_u.size(), cudaMemcpyHostToDevice,
                                       stream));

            std::vector<std::byte> raw_d(ed_ti->bytes);
            bundle->read_bytes(ed_ti->name, raw_d.data(), raw_d.size());
            void* dev_d = w->heap.alloc(raw_d.size(), k_align);
            CUDA_CHECK(cudaMemcpyAsync(dev_d, raw_d.data(), raw_d.size(), cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_setup(stream);

            const auto fmt_u = model::storage_to_expert(eu_ti->storage);
            const auto fmt_d = model::storage_to_expert(ed_ti->storage);
            SEPPIA_CHECK(fmt_u.has_value() && fmt_d.has_value(),
                         "nemochonk::mtp: unsupported MoE expert storage format");
            w->moe.experts.w13 = dev_u;
            w->moe.experts.w2 = dev_d;
            w->moe.experts.w13_format = *fmt_u;
            w->moe.experts.w2_format = *fmt_d;
            w->moe.experts.gate_up = weights::GateUpLayout::nongated;
            if (*fmt_d == weights::ExpertFormat::mxfp4 && (arch.moe_latent_dim % 128) == 0 &&
                (arch.moe_inter_size % 32) == 0) {
                kernels::moe::repack_mxfp4_col_g32_inplace(
                    dev_d, m.experts, arch.moe_latent_dim, arch.moe_inter_size, stream);
                w->moe.experts.w2_layout = weights::ExpertLayout::mxfp4_col_g32;
            }
        } else if (const auto it_e0 = canon_to_raw.find("mtp.blk.0.experts.0.w1.trellis");
                   it_e0 != canon_to_raw.end()) {
            const std::size_t e0_pos = it_e0->second.rfind("0.w1.trellis");
            SEPPIA_CHECK(e0_pos != std::string::npos,
                         "nemochonk::mtp: unexpected EXL3 expert stem " + it_e0->second);
            model::Exl3ExpertSlabRequest er{
                .prefix = it_e0->second.substr(0, e0_pos),
                .gate_name = {},
                .up_name = "w1",
                .down_name = "w2",
                .num_experts = m.experts,
                .inter = arch.moe_inter_size,
                .hidden = arch.moe_latent_dim,
                .on_host = false,
            };
            w->moe.experts = model::exl3_load_expert_slab(*bundle, uploader, alloc_gpu, stream, er);
            w->moe.experts.gate_up = weights::GateUpLayout::nongated;
        } else {
            const bool w2_col_g32 =
                (arch.moe_latent_dim % 128) == 0 && (arch.moe_inter_size % 32) == 0;
            const std::size_t w1_exp_b = static_cast<std::size_t>(arch.moe_inter_size) *
                                         static_cast<std::size_t>(arch.moe_latent_dim) / 32u * 17u;
            const std::size_t w2_exp_b = static_cast<std::size_t>(arch.moe_latent_dim) *
                                         static_cast<std::size_t>(arch.moe_inter_size) / 32u * 17u;
            auto* dst_w1 = static_cast<std::byte*>(
                w->heap.alloc(w1_exp_b * static_cast<std::size_t>(m.experts), k_align));
            auto* dst_w2 = static_cast<std::byte*>(
                w->heap.alloc(w2_exp_b * static_cast<std::size_t>(m.experts), k_align));
            std::vector<uint8_t> bw1(w1_exp_b), bw2(w2_exp_b), raw_u8, raw_sc;
            for (int e = 0; e < m.experts; ++e) {
                const std::string ep = "mtp.blk.0.experts." + std::to_string(e) + ".";
                const auto* w1_ti = find_canon_or(ep + "w1.weight", {});
                const auto* s1_ti = find_canon_or(ep + "w1.weight_scale", {});
                const auto* w2_ti = find_canon_or(ep + "w2.weight", {});
                const auto* s2_ti = find_canon_or(ep + "w2.weight_scale", {});
                SEPPIA_CHECK(w1_ti && s1_ti && w2_ti && s2_ti,
                             "nemochonk::mtp: missing per-expert MXFP4 tensor");
                raw_u8.resize(w1_ti->bytes);
                raw_sc.resize(s1_ti->bytes);
                bundle->read_bytes(w1_ti->name, raw_u8.data(), raw_u8.size());
                bundle->read_bytes(s1_ti->name, raw_sc.data(), raw_sc.size());
                repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), bw1.data(),
                                                    arch.moe_inter_size, arch.moe_latent_dim);
                CUDA_CHECK(cudaMemcpyAsync(dst_w1 + static_cast<std::size_t>(e) * w1_exp_b,
                                           bw1.data(), w1_exp_b, cudaMemcpyHostToDevice, stream));
                raw_u8.resize(w2_ti->bytes);
                raw_sc.resize(s2_ti->bytes);
                bundle->read_bytes(w2_ti->name, raw_u8.data(), raw_u8.size());
                bundle->read_bytes(s2_ti->name, raw_sc.data(), raw_sc.size());
                if (w2_col_g32) {
                    repack_mxfp4_even_odd_to_col_g32(raw_u8.data(), raw_sc.data(), bw2.data(),
                                                     arch.moe_latent_dim, arch.moe_inter_size);
                } else {
                    repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), bw2.data(),
                                                        arch.moe_latent_dim, arch.moe_inter_size);
                }
                CUDA_CHECK(cudaMemcpyAsync(dst_w2 + static_cast<std::size_t>(e) * w2_exp_b,
                                           bw2.data(), w2_exp_b, cudaMemcpyHostToDevice, stream));
                if ((e & 15) == 15) cuda::sync_setup(stream);
            }
            cuda::sync_setup(stream);
            w->moe.experts.w13 = dst_w1;
            w->moe.experts.w2 = dst_w2;
            w->moe.experts.w13_format = weights::ExpertFormat::mxfp4;
            w->moe.experts.w2_format = weights::ExpertFormat::mxfp4;
            w->moe.experts.gate_up = weights::GateUpLayout::nongated;
            if (w2_col_g32) w->moe.experts.w2_layout = weights::ExpertLayout::mxfp4_col_g32;
        }
    } else {
        const auto* w1_ti = find_canon_or(
            "mtp.blk.0.ffn_up.weight",
            {bp + "ffn_up.weight", ml + "feed_forward.w1.weight",
             lml + "feed_forward.w1.weight", mp + "ffn_up.weight"});
        const int inter =
            (w1_ti != nullptr && w1_ti->shape.size() >= 2) ? static_cast<int>(w1_ti->shape[1])
                                                           : arch.dense_inter_size;
        w->dense_ffn.w1 = load_dense_or_exl3(
            "mtp.blk.0.ffn_up.weight",
            {bp + "ffn_up.weight", ml + "feed_forward.w1.weight",
             lml + "feed_forward.w1.weight", mp + "ffn_up.weight"},
            inter, m.hidden);
        w->dense_ffn.w2 = load_dense_or_exl3(
            "mtp.blk.0.ffn_down.weight",
            {bp + "ffn_down.weight", ml + "feed_forward.w2.weight",
             lml + "feed_forward.w2.weight", mp + "ffn_down.weight"},
            m.hidden, inter);
    }

    const auto* onorm_ti = find_canon_or(
        "mtp.shared_head_norm.weight",
        {bp + "nextn.shared_head_norm.weight", mp + "norm.weight", "language_model.mtp.norm.weight",
         ml + "norm.weight", lml + "norm.weight", bp + "output_norm.weight"});
    if (onorm_ti != nullptr) {
        w->out_norm =
            upload_f32(w->heap, *bundle, *onorm_ti, static_cast<std::size_t>(m.hidden), stream);
    } else {
        w->out_norm = rt.weights().output_norm;
    }

    if (!w->heap.is_fallback()) w->heap.trim();
    w->hash = math::hash_combine(rt.model_hash(), static_cast<uint64_t>(w->cfg.depth));
    return w;
}


namespace {

kv::Format resolve_mtp_kv_format(kv::Format trunk_fmt, bool has_fp8) noexcept {
    if (kv::is_sealed(trunk_fmt)) {
        return has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    }
    return trunk_fmt;
}

bool can_pack_draft_q4_0(const weights::Dense& src) noexcept {
    if (src.data == nullptr || src.rows <= 0 || src.cols <= 0 || (src.cols % 32) != 0) return false;
    if (src.layout != weights::DenseLayout::row_major || src.row_map != nullptr) return false;
    switch (src.format) {
        case weights::DenseFormat::bf16:
        case weights::DenseFormat::mxfp8:
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::q8_0:
            return true;
        default:
            return false;
    }
}


}  // namespace

MtpDrafter::MtpDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      weights_(load_mtp_weights(rt, settings, rt.stream())),
      kv_fmt_(resolve_mtp_kv_format(rt.kv_format(), rt.facts().has_fp8)) {
    constexpr int k_mtp_calibrated_max_depth = 6;
    const int base_depth = weights_->cfg.depth > 0 ? weights_->cfg.depth : k_mtp_default_depth;
    const int req_depth =
        settings.max_tokens_explicit && settings.max_tokens > 0
            ? settings.max_tokens
            : std::max(base_depth, k_mtp_calibrated_max_depth);
    max_steps_ = std::clamp(req_depth, 1, k_max_decode_m - 1);
    if (!settings.max_tokens_explicit && settings.max_verify_nodes >= 2) {
        max_steps_ = std::min(max_steps_, settings.max_verify_nodes - 1);
    }
    initial_steps_ = (settings.initial_mtp_depth > 0 && !settings.max_tokens_explicit)
                         ? std::clamp(settings.initial_mtp_depth, 1, max_steps_)
                         : std::clamp(base_depth, 1, max_steps_);
    active_steps_ = initial_steps_;
    max_tokens_explicit_ = settings.max_tokens_explicit;
    min_confidence_ = settings.min_confidence;
    min_confidence_explicit_ = settings.min_confidence_explicit;
    uint64_t fp = math::hash_combine(weights_->hash, static_cast<uint64_t>(max_steps_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(kv_fmt_));
    fingerprint_hash_ = fp;
    alloc_kv_and_buffers(std::max(max_ctx_tokens, 64), rt.stream());
}

MtpDrafter::~MtpDrafter() noexcept {
    batch_staging_.drain_teardown();
    if (batch_tok_in_flight_) {
        cuda::drain_teardown(batch_tok_done_);
        batch_tok_in_flight_ = false;
    }
    batch_graphs_.clear();
    if (rt_.stream() != nullptr) {
        cuda::drain_teardown(rt_.stream());
    }
    rt_.invalidate_step_graphs();
}

MtpSlotPoolSpec MtpDrafter::make_pool_spec(int slot0_ctx) const noexcept {
    constexpr int k_mtp_extra_slot_ctx = 4096;
    const int page_toks = kernels::attn::k_kv_page_tokens;
    const int capped_ctx = math::align_up(std::max(slot0_ctx, 64), page_toks);
    const int extra_ctx = math::align_up(std::min(capped_ctx, k_mtp_extra_slot_ctx), page_toks);
    const ModelConfig& m = rt_.config();
    const KvLayerBytes kb0 = single_layer_kv_bytes(kv_fmt_, capped_ctx, m);
    const KvLayerBytes kbe = single_layer_kv_bytes(kv_fmt_, extra_ctx, m);

    MtpSlotPoolSpec spec{};
    spec.max_slots = k_mtp_max_neural_slots;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = capped_ctx;
    spec.extra_slot_ctx_tokens = extra_ctx;
    spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = kb0.k,
        .v_bytes = kb0.v,
        .aux_bytes = kb0.aux,
        .extra_plane_bytes = weights_->has_indexer ? kb0.pool : std::size_t{0},
    };
    spec.extra_planes = MtpPlaneBytes{
        .k_bytes = kbe.k,
        .v_bytes = kbe.v,
        .aux_bytes = kbe.aux,
        .extra_plane_bytes = weights_->has_indexer ? kbe.pool : std::size_t{0},
    };
    spec.pending_h_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
    spec.extra_vram_budget_bytes = (rt_.facts().vram_bytes <= (std::size_t{28} << 30))
                                       ? (std::size_t{128} << 20)
                                       : (std::size_t{256} << 20);
    spec.paged_kv = true;
    spec.kv_page_tokens = page_toks;
    return spec;
}

void MtpDrafter::bind_slot0_pointers() noexcept {
    if (!slot_pool_.initialized()) return;
    const MtpSlotView& s0 = slot_pool_.slot(0);
    kv_k_ = s0.kv_k;
    kv_v_ = s0.kv_v;
    kv_aux_ = s0.kv_aux;
    idx_k_pool_ = static_cast<uint8_t*>(s0.extra_plane);
    dev_last_h_ = reinterpret_cast<__nv_bfloat16*>(s0.pending_h_bf16);
}

void MtpDrafter::allocate_batch_scratch() {
    if (!slot_pool_.initialized() || slot_pool_.slot_count() <= 1) {
        batch_scratch_arena_ = cuda::Arena{};
        return;
    }
    const int dim = rt_.config().hidden;
    const int n_slots = slot_pool_.slot_count();
    const int max_exec = bucket_mtp_batch_slots(std::min(n_slots, k_mtp_max_batch_slots));
    std::size_t bytes = 4096;
    const weights::Dense* full_head = &rt_.weights().lm_head;
    for (int exec_m : {1, 2, 4, 8, 12, 16}) {
        if (exec_m > max_exec) continue;
        for (bool sparse : {false, true}) {
            if (sparse && !weights_->has_indexer) continue;
            for (bool stoch : {false, true}) {
                nn::Ctx m_b = nn::Ctx::measure();
                emit_batch_propose(m_b, exec_m, 1, sparse, max_ctx_, stoch, false, false,
                                   full_head, full_head);
                bytes = std::max(bytes, m_b.total_bytes());
            }
        }
    }
    const int obs_slots = std::min(n_slots, k_mtp_max_batch_slots);
    for (int obs_m : {8, 16, 32, 64}) {
        nn::Ctx m_obs = nn::Ctx::measure();
        auto sc = m_obs.scope();
        auto h_in = m_obs.alloc<__nv_bfloat16>(obs_m, dim);
        emit_batch_step(m_obs, obs_m, obs_slots, 0, nullptr, nullptr, h_in.data, nullptr, true,
                        false, 0, nullptr, false, false, nullptr);
        bytes = std::max(bytes, m_obs.total_bytes());
    }
    batch_scratch_arena_.resize(bytes);
}

void MtpDrafter::alloc_kv_and_buffers(int max_ctx_tokens, Stream stream) {
    const MtpSlotPoolSpec spec = make_pool_spec(max_ctx_tokens);
    max_ctx_ = spec.slot0_ctx_tokens;
    slot_pool_.init(spec, 1, std::numeric_limits<std::size_t>::max(), stream);
    bind_slot0_pointers();
    batch_staging_.init(stream);
    batch_tok_done_ = cuda::Event::create();

    const ModelConfig& m = rt_.config();
    Bump ib;
    const std::size_t ptok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t pcnt_off = model::bump_offset(ib, sizeof(int32_t));
    const std::size_t sout_off = model::bump_offset(ib, sizeof(StepOutHost));
    const std::size_t clh_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t sh0_off = model::bump_offset(
        ib, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(m.hidden) *
                sizeof(uint16_t));
    const std::size_t sh1_off = model::bump_offset(
        ib, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(m.hidden) *
                sizeof(uint16_t));
    const std::size_t stok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t spos_off = model::bump_offset(ib, k_max_decode_m * 2u * sizeof(int64_t));
    const std::size_t slog_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.vocab_size) * sizeof(float));
    io_arena_ = cuda::Arena(ib.offset);
    CUDA_CHECK(cudaMemsetAsync(io_arena_.data(), 0, ib.offset, stream));
    auto* ibase = static_cast<std::byte*>(io_arena_.data());
    dev_prop_tokens_ = reinterpret_cast<int32_t*>(ibase + ptok_off);
    dev_prop_count_ = reinterpret_cast<int32_t*>(ibase + pcnt_off);
    dev_step_out_ = reinterpret_cast<StepOutHost*>(ibase + sout_off);
    dev_step_tok_out_ = &dev_step_out_->tok;
    dev_step_prob_ = &dev_step_out_->prob;
    dev_ckpt_last_h_ = reinterpret_cast<__nv_bfloat16*>(ibase + clh_off);
    dev_step_h_[0] = reinterpret_cast<__nv_bfloat16*>(ibase + sh0_off);
    dev_step_h_[1] = reinterpret_cast<__nv_bfloat16*>(ibase + sh1_off);
    dev_step_tok_ = reinterpret_cast<int32_t*>(ibase + stok_off);
    dev_step_pos_ = reinterpret_cast<int64_t*>(ibase + spos_off);
    dev_logits_ = reinterpret_cast<float*>(ibase + slog_off);

    const std::size_t h_stage_b =
        math::align_up(sizeof(HostStepSlot) * k_host_stage_slots, k_align);
    const std::size_t h_out_b = math::align_up(sizeof(StepOutHost), k_align);
    const std::size_t h_btok_b =
        math::align_up(static_cast<std::size_t>(64) * sizeof(int32_t), k_align);
    auto hpin = cuda::try_pin(h_stage_b + h_out_b + h_btok_b);
    SEPPIA_CHECK(hpin.has_value(), "nemochonk::mtp: failed to pin host IO buffer");
    host_io_pinned_ = std::move(*hpin);
    auto* hp = static_cast<std::byte*>(host_io_pinned_.data());
    host_stage_ = reinterpret_cast<HostStepSlot*>(hp);
    host_stage_idx_ = 0;
    host_step_out_ = reinterpret_cast<StepOutHost*>(hp + h_stage_b);
    host_batch_tok_stage_ = reinterpret_cast<int32_t*>(hp + h_stage_b + h_out_b);
    cuda::sync_setup(stream);
}

void MtpDrafter::ensure_prompt_tok_cap(int tokens) {
    if (tokens <= prompt_tok_cap_ && dev_prompt_toks_ != nullptr) return;
    const int cap = std::max(tokens, 64);
    prompt_tok_arena_ = cuda::Arena(static_cast<std::size_t>(cap) * sizeof(int32_t));
    dev_prompt_toks_ = static_cast<int32_t*>(prompt_tok_arena_.data());
    prompt_tok_cap_ = cap;
}

const weights::Dense& MtpDrafter::ensure_draft_lm_head(Stream stream) {
    if (draft_lm_head_128k_.data != nullptr) return draft_lm_head_128k_;
    if (draft_head_q4_attempted_) return rt_.weights().lm_head;
    draft_head_q4_attempted_ = true;

    const weights::Dense& src_full = rt_.weights().lm_head;
    if (!can_pack_draft_q4_0(src_full)) {
        if (src_full.format == weights::DenseFormat::q4_0) {
            kernels::dense::q8_1_prewarm_scratch(stream);
        }
        return src_full;
    }

    const int wide_rows =
        (src_full.rows > k_mtp_wide_vocab) ? k_mtp_wide_vocab : (src_full.rows & ~15);
    const auto sliced_src =
        (wide_rows > 0 && wide_rows < src_full.rows)
            ? weights::slice_rows(src_full, 0, wide_rows)
            : std::optional<weights::Dense>{src_full};
    const weights::Dense src = sliced_src.value_or(src_full);
    const int narrow_rows =
        (src.rows > k_mtp_narrow_vocab) ? k_mtp_narrow_vocab : (src.rows & ~15);

    const std::size_t n_blocks =
        static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols / 32);
    const std::size_t need_bytes = n_blocks * 18u;
    constexpr std::size_t k_headroom_bytes = std::size_t{256} << 20;
    const std::size_t usable =
        vram::usable_bytes_above_floor(-1, rt_.runtime_cfg().vram_floor_bytes + k_headroom_bytes);
    if (usable < need_bytes) {
        perf::state().note("mtp_q4_head_oom", "nemochonk::mtp: Q4_0 draft head skipped (low VRAM)");
        return src_full;
    }

    const std::size_t s8tc_bytes =
        kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q4_0, src.rows, src.cols);
    const std::size_t chunk_scratch_bytes =
        kernels::dense::q4_0_s8tc_chunk_scratch_bytes(src.rows, src.cols);
    const bool s8tc_eligible = (rt_.facts().cc_major >= 8 && s8tc_bytes > 0);
    const bool use_s8tc = s8tc_eligible && (usable >= s8tc_bytes + chunk_scratch_bytes);

    weights::Dense d{};
    d.rows = src.rows;
    d.cols = src.cols;
    d.format = weights::DenseFormat::q4_0;
    if (use_s8tc) {
        draft_head_q4_arena_ = cuda::Arena(s8tc_bytes);
        kernels::dense::pack_dense_to_q4_0_s8tc_chunked(src, draft_head_q4_arena_.data(), stream);
        d.layout = weights::DenseLayout::s8tc_16x32;
        draft_head_q4_bytes_ = s8tc_bytes;
    } else {
        if (s8tc_eligible) {
            perf::state().note("mtp_q4_head_row_major",
                               "nemochonk::mtp: Q4_0 draft head fell back to row_major (low VRAM)");
        }
        draft_head_q4_arena_ = cuda::Arena(need_bytes);
        kernels::dense::pack_dense_to_q4_0(src, draft_head_q4_arena_.data(), stream);
        d.layout = weights::DenseLayout::row_major;
        draft_head_q4_bytes_ = need_bytes;
    }
    kernels::dense::q8_1_prewarm_scratch(stream);
    d.data = draft_head_q4_arena_.data();
    draft_lm_head_128k_ = d;
    if (narrow_rows > 0 && narrow_rows < d.rows) {
        draft_lm_head_64k_ = weights::slice_rows(d, 0, narrow_rows).value_or(d);
    } else {
        draft_lm_head_64k_ = d;
    }
    return draft_lm_head_128k_;
}


}  // namespace seppia::models::nemochonk
