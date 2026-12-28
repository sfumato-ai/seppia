#include "models/deepseek/load.h"
#include "models/deepseek/probe.h"

#include "core/check.h"
#include "weights/repack.h"
#include "weights/io/checkpoint.h"
#include "cuda/check.h"
#include "core/json.h"
#include "core/log.h"
#include "core/math.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/uploader.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "weights/host_table.h"
#include "models/common/loader.h"
#include "weights/nvfp4_reorder.h"
#include "weights/layout.h"
#include "models/deepseek/expert_layout.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

constexpr double k_gib_bytes = 1073741824.0;
constexpr double k_mib_bytes = 1048576.0;

void* upload_host_bytes(models::Loader& loader, const void* src, std::size_t bytes) {
    if (bytes == 0) return nullptr;
    void* dst = loader.heap().alloc(bytes, weights::k_align_bytes);
    const cuda::UploadSlice sl{nullptr, 0, bytes, dst, static_cast<const std::byte*>(src)};
    loader.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), loader.stream());
    return dst;
}

void* alloc_zeroed(models::Loader& loader, std::size_t bytes) {
    if (bytes == 0) return nullptr;
    void* dst = loader.heap().alloc(bytes, weights::k_align_bytes);
    CUDA_CHECK(cudaMemsetAsync(dst, 0, bytes, loader.stream()));
    return dst;
}

std::size_t tensor_numel(const weights::checkpoint::TensorInfo& ti) noexcept {
    std::size_t n = 1;
    for (int64_t d : ti.shape) n *= static_cast<std::size_t>(d > 0 ? d : 0);
    return n;
}

std::vector<float> read_tensor_f32(const weights::checkpoint::Bundle& b, const std::string& name,
                                   std::size_t expected_elems) {
    const weights::checkpoint::TensorInfo* ti = b.find(name);
    if (ti == nullptr) return {};
    const auto src = b.read_f32(ti->name);
    std::vector<float> vals(expected_elems, 0.0f);
    const std::size_t n = std::min(expected_elems, src.size());
    std::memcpy(vals.data(), src.data(), n * sizeof(float));
    return vals;
}

const float* load_f32_vec(models::Loader& loader, const TensorSlot& slot, std::size_t count,
                          float default_val) {
    if (slot.weight.empty()) {
        std::vector<float> fill(count, default_val);
        return loader.upload_f32(fill);
    }
    const auto vals = read_tensor_f32(loader.bundle(), slot.weight, count);
    if (vals.empty()) {
        std::vector<float> fill(count, default_val);
        return loader.upload_f32(fill);
    }
    return loader.upload_f32(vals);
}

const float* load_hc_scale(models::Loader& loader, const TensorSlot& slot, int hc,
                           float default_val) {
    const std::size_t hc_rows = static_cast<std::size_t>(2 * hc + hc * hc);
    std::vector<float> vals(hc_rows, default_val);
    const weights::checkpoint::Bundle& b = loader.bundle();
    if (!slot.weight.empty() && b.find(slot.weight) != nullptr) {
        const auto src = b.read_f32(slot.weight);
        if (src.size() == 3u) {
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(i)] = src[0];
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(hc + i)] = src[1];
            for (int i = 0; i < hc * hc; ++i) vals[static_cast<std::size_t>(2 * hc + i)] = src[2];
        } else if (!src.empty()) {
            const std::size_t n = std::min(hc_rows, src.size());
            std::memcpy(vals.data(), src.data(), n * sizeof(float));
        }
    }
    return loader.upload_f32(vals);
}

bool encode_exact_e4m3(float v, uint8_t& out_code) noexcept {
    if (!std::isfinite(v)) return false;
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const float a = std::fabs(v);
    if (a == 0.0f) {
        out_code = sign;
        return true;
    }
    if (a > 448.0f) return false;
    int exp = 0;
    const float frac = std::frexp(a, &exp);
    const int unbiased = exp - 1;
    if (unbiased >= -6) {
        const int e_field = unbiased + 7;
        if (e_field > 15) return false;
        const float scaled = frac * 16.0f;
        const int m_int = static_cast<int>(std::nearbyint(scaled));
        if (std::fabs(scaled - static_cast<float>(m_int)) > 1e-6f) return false;
        const int mant = m_int - 8;
        if (mant < 0 || mant > 7 || (e_field == 15 && mant == 7)) return false;
        out_code = static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_field) << 3) |
                                        static_cast<uint8_t>(mant));
        return true;
    }
    const float sub_scaled = std::ldexp(a, 9);
    const int mant = static_cast<int>(std::nearbyint(sub_scaled));
    if (mant < 0 || mant > 7 || std::fabs(sub_scaled - static_cast<float>(mant)) > 1e-6f) {
        return false;
    }
    out_code = static_cast<uint8_t>(sign | static_cast<uint8_t>(mant));
    return true;
}

bool try_narrow_f32_to_mxfp8_block32(const std::vector<float>& vals, int rows, int cols,
                                     std::vector<uint8_t>& out_codes,
                                     std::vector<uint8_t>& out_scales) {
    if (rows <= 0 || cols <= 0 || (rows % 32) != 0 || (cols % 32) != 0) return false;
    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (vals.size() < n) return false;
    const int br_n = rows / 32;
    const int bc_n = cols / 32;
    out_codes.resize(n);
    out_scales.resize(static_cast<std::size_t>(br_n) * static_cast<std::size_t>(bc_n));

    for (int br = 0; br < br_n; ++br) {
        for (int bc = 0; bc < bc_n; ++bc) {
            float amax = 0.0f;
            for (int r = 0; r < 32; ++r) {
                const std::size_t row_off =
                    static_cast<std::size_t>(br * 32 + r) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(bc * 32);
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(vals[row_off + static_cast<std::size_t>(j)]));
                }
            }
            const int e0 = (amax > 0.0f) ? static_cast<int>(std::ceil(std::log2(amax / 448.0f))) : 0;
            bool fit = false;
            constexpr int k_deltas[3] = {0, 1, -1};
            for (int d : k_deltas) {
                const int e = e0 + d;
                if (e + 127 < 1 || e + 127 > 254) continue;
                const float inv = std::ldexp(1.0f, -e);
                fit = true;
                for (int r = 0; fit && r < 32; ++r) {
                    const std::size_t row_off =
                        static_cast<std::size_t>(br * 32 + r) * static_cast<std::size_t>(cols) +
                        static_cast<std::size_t>(bc * 32);
                    for (int j = 0; fit && j < 32; ++j) {
                        const std::size_t idx = row_off + static_cast<std::size_t>(j);
                        fit = encode_exact_e4m3(vals[idx] * inv, out_codes[idx]);
                    }
                }
                if (fit) {
                    out_scales[static_cast<std::size_t>(br) * static_cast<std::size_t>(bc_n) +
                               static_cast<std::size_t>(bc)] = static_cast<uint8_t>(e + 127);
                    break;
                }
            }
            if (!fit) {
                out_codes.clear();
                out_scales.clear();
                return false;
            }
        }
    }
    return true;
}

weights::Dense load_dense(models::Loader& loader, const TensorSlot& slot, int rows, int cols,
                          bool allow_missing = false, bool allow_nvfp4_swizzle = false,
                          bool try_narrow_fp8 = false, std::size_t* saved_bytes = nullptr,
                          bool force_bf16 = false, bool allow_s8tc = true) {
    weights::Dense d{};
    d.rows = rows;
    d.cols = cols;
    d.format = weights::QuantFormat::bf16;
    if (slot.weight.empty()) {
        if (!allow_missing) {
            throw std::runtime_error("deepseek::load: missing required dense tensor");
        }
        d.data = alloc_zeroed(loader, static_cast<std::size_t>(rows) * cols * sizeof(uint16_t));
        return d;
    }
    const weights::checkpoint::Bundle& b = loader.bundle();
    const weights::checkpoint::TensorInfo* ti = b.find(slot.weight);
    SEPPIA_CHECK(ti != nullptr, "deepseek::load: missing tensor in bundle");
    const bool has_lora = loader.has_lora(slot.weight);

    if (!has_lora && try_narrow_fp8 && !force_bf16 &&
        (ti->storage == weights::Storage::f16 || ti->storage == weights::Storage::bf16) &&
        (rows % 32) == 0 && (cols % 32) == 0) {
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const std::vector<float> f32 = read_tensor_f32(b, slot.weight, n);
        std::vector<uint8_t> codes;
        std::vector<uint8_t> scales;
        if (try_narrow_f32_to_mxfp8_block32(f32, rows, cols, codes, scales)) {
            d.format = weights::QuantFormat::mxfp8_block32;
            d.data = upload_host_bytes(loader, codes.data(), codes.size());
            d.scales = upload_host_bytes(loader, scales.data(), scales.size());
            if (saved_bytes != nullptr) {
                const std::size_t orig_b = n * sizeof(uint16_t);
                const std::size_t new_b = codes.size() + scales.size();
                if (orig_b > new_b) *saved_bytes += (orig_b - new_b);
            }
            return d;
        }
    }

    const weights::checkpoint::TensorInfo* sc_ti = slot.scale.empty() ? nullptr : b.find(slot.scale);
    const weights::checkpoint::TensorInfo* fac_ti = slot.factor.empty() ? nullptr : b.find(slot.factor);
    if (!has_lora && !force_bf16 && ti->storage == weights::Storage::fp8_e4m3 && sc_ti != nullptr &&
        weights::is_e8m0_scale_storage(sc_ti->storage)) {
        d.format = weights::QuantFormat::mxfp8_block32;
        d.data = loader.raw_upload(*ti);
        d.scales = loader.raw_upload(*sc_ti);
        return d;
    }

    const std::string_view stem = lora::strip_weight_suffix(slot.weight);
    if (!has_lora && !force_bf16 && ti->storage == weights::Storage::u8 && fac_ti != nullptr &&
        !weights::probe_nvfp4_dense(b, stem).has_value()) {
        d.format = weights::QuantFormat::nvfp4;
        d.data = loader.raw_upload(*ti);
        if (sc_ti != nullptr) d.scales = loader.raw_upload(*sc_ti);
        const auto fvals = read_tensor_f32(b, slot.factor, tensor_numel(*fac_ti));
        if (!fvals.empty()) d.global_scale = fvals[0];
        if (!slot.input_scale.empty()) {
            const weights::checkpoint::TensorInfo* in_ti = b.find(slot.input_scale);
            if (in_ti != nullptr && weights::is_float_storage(in_ti->storage)) {
                d.act.scale = weights::read_nvfp4_input_scale(b, slot.input_scale, false);
            }
        }
        if (d.act.scale <= 0.0f) {
            d.act.decode = weights::ActMode::a16;
            d.act.prefill = weights::ActMode::a16;
        }
        if (d.scales != nullptr && sc_ti != nullptr &&
            weights::should_swizzle_nvfp4_dense(rows, cols, d.act.scale, d.act.prefill,
                                                allow_nvfp4_swizzle)) {
            const std::size_t expect_s =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
            SEPPIA_CHECK(sc_ti->bytes == expect_s,
                         "deepseek::load: nvfp4 scale size mismatch for " + sc_ti->name);
            loader.flush();
            const std::size_t swz_bytes = seppia::kernels::dense::nvfp4_swizzled_scale_bytes(rows, cols);
            auto* swz =
                static_cast<uint8_t*>(loader.heap().alloc(swz_bytes, weights::k_align_bytes));
            seppia::kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(d.scales), rows,
                                                       cols, swz, loader.stream());
            d.swizzled_scales = swz;
        }
        return d;
    }

    DenseLoadConfig dcfg{};
    if (force_bf16) dcfg.force_fmt = weights::QuantFormat::bf16;
    dcfg.allow_s8tc = allow_s8tc;
    dcfg.allow_fp8_repack = false;
    dcfg.allow_nvfp4_swizzle = allow_nvfp4_swizzle;
    return loader.load_dense(slot.weight, rows, cols, dcfg);
}

std::vector<std::string> load_vocab_pieces(const weights::checkpoint::Bundle& bundle) {
    if (const weights::gguf::File* gf = bundle.gguf(); gf != nullptr) {
        if (const auto* toks = gf->kv_string_array("tokenizer.ggml.tokens");
            toks != nullptr && !toks->empty()) {
            return *toks;
        }
    }
    const auto tok_json = weights::checkpoint::read_optional_meta_text(bundle.path(), "tokenizer.json");
    if (!tok_json.has_value()) return {};
    try {
        const nlohmann::json j = parse::json_checked<nlohmann::json>(*tok_json);
        if (!j.contains("model") || !j["model"].contains("vocab") ||
            !j["model"]["vocab"].is_object()) {
            return {};
        }
        const auto& vocab = j["model"]["vocab"];
        int max_id = -1;
        for (const auto& [k, v] : vocab.items()) {
            if (v.is_number_integer()) max_id = std::max(max_id, v.get<int>());
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (const auto& at : j["added_tokens"]) {
                if (at.contains("id") && at["id"].is_number_integer()) {
                    max_id = std::max(max_id, at["id"].get<int>());
                }
            }
        }
        if (max_id < 0) return {};
        std::vector<std::string> pieces(static_cast<std::size_t>(max_id + 1));
        for (const auto& [k, v] : vocab.items()) {
            if (v.is_number_integer()) {
                const int id = v.get<int>();
                if (id >= 0 && static_cast<std::size_t>(id) < pieces.size()) {
                    pieces[static_cast<std::size_t>(id)] = k;
                }
            }
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (const auto& at : j["added_tokens"]) {
                if (at.contains("id") && at["id"].is_number_integer() && at.contains("content") &&
                    at["content"].is_string()) {
                    const int id = at["id"].get<int>();
                    if (id >= 0 && static_cast<std::size_t>(id) < pieces.size()) {
                        pieces[static_cast<std::size_t>(id)] = at["content"].get<std::string>();
                    }
                }
            }
        }
        return pieces;
    } catch (...) {
        return {};
    }
}

weights::Expert load_experts_resident(models::Loader& loader, const LayerExpertMeta& meta,
                                      int experts, int hidden, int inter) {
    const weights::checkpoint::Bundle& b = loader.bundle();
    weights::Expert ex{};
    ex.gate_up = weights::GateUpLayout::split;
    ex.w13_format = meta.w13_fmt;
    ex.w2_format = meta.w2_fmt;

    auto upload_single = [&](const weights::checkpoint::TensorInfo* ti, const weights::checkpoint::TensorInfo* sti,
                             const weights::checkpoint::TensorInfo* fti, int rows_per_e, int cols,
                             bool is_gate_up, const void*& wptr, const void*& sptr,
                             const float*& fptr) {
        if (ti->storage == weights::Storage::nvfp4_ggml) {
            const auto raw = b.read_bytes(ti->name);
            const std::size_t code_bytes = static_cast<std::size_t>(experts) *
                                           static_cast<std::size_t>(rows_per_e) * (cols / 2);
            const std::size_t scale_bytes = static_cast<std::size_t>(experts) *
                                            static_cast<std::size_t>(rows_per_e) * (cols / 16);
            std::vector<uint8_t> codes(code_bytes);
            std::vector<uint8_t> scales(scale_bytes);
            if (is_gate_up) {
                weights::reorder_nvfp4_gate_up_experts(raw.data(), experts, rows_per_e / 2, cols,
                                                     codes.data(), scales.data());
                ex.gate_up = weights::GateUpLayout::interleaved;
            } else {
                weights::reorder_nvfp4_down_experts(raw.data(), experts, rows_per_e, cols,
                                                  codes.data(), scales.data());
            }
            wptr = upload_host_bytes(loader, codes.data(), codes.size());
            sptr = upload_host_bytes(loader, scales.data(), scales.size());
            const std::vector<float> factors =
                weights::read_gguf_nvfp4_expert_scales(b, ti->name, experts);
            fptr = loader.upload_f32(factors);
            return;
        }
        if (ti->storage == weights::Storage::u8 && sti != nullptr && fti == nullptr) {
            const auto raw = b.read_bytes(ti->name);
            const auto sraw = b.read_bytes(sti->name);
            const int total_rows = experts * rows_per_e;
            const std::size_t n_blk =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
            std::vector<uint8_t> ggml(n_blk * 17u);
            weights::repack_mxfp4_hf_to_ggml(
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()),
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sraw.data()),
                                         sraw.size()),
                ggml, total_rows, cols);
            wptr = upload_host_bytes(loader, ggml.data(), ggml.size());
            return;
        }
        wptr = loader.raw_upload(*ti);
        if (sti != nullptr) sptr = loader.raw_upload(*sti);
        if (fti != nullptr) {
            const auto fv = read_tensor_f32(b, fti->name, tensor_numel(*fti));
            fptr = loader.upload_f32(fv);
        }
    };

    if (meta.w1_ti) {
        if (meta.w1_ti->storage == weights::Storage::nvfp4_ggml) {
            const models::GgufNvfp4SeparateGateUpOut res =
                models::upload_gguf_nvfp4_separate_gate_up_experts(
                    b, *meta.w1_ti, *meta.w3_ti, experts, inter, hidden, loader.heap(), nullptr,
                    loader.uploader(), loader.stream());
            ex.w13 = res.w13;
            ex.w13_scale = res.w13_scale;
            ex.w13_factor = loader.upload_f32(res.factors);
            ex.gate_up = weights::GateUpLayout::interleaved;
        } else {
            const std::size_t half = meta.layout.plane_strides[0] / 2u;
            const std::size_t total_w13 =
                meta.layout.plane_strides[0] * static_cast<std::size_t>(experts);
            auto* dst =
                static_cast<std::byte*>(loader.heap().alloc(total_w13, weights::k_align_bytes));
            for (int e = 0; e < experts; ++e) {
                const std::size_t src_off = static_cast<std::size_t>(e) * half;
                const std::size_t dst_off =
                    static_cast<std::size_t>(e) * meta.layout.plane_strides[0];
                loader.queue_slice(*meta.w1_ti, dst + dst_off, src_off, half);
                loader.queue_slice(*meta.w3_ti, dst + dst_off + half, src_off, half);
            }
            ex.w13 = dst;
        }
    } else {
        upload_single(meta.w13_ti, meta.w13_scale_ti, meta.w13_factor_ti, 2 * inter, hidden, true,
                      ex.w13, ex.w13_scale, ex.w13_factor);
    }

    upload_single(meta.w2_ti, meta.w2_scale_ti, meta.w2_factor_ti, hidden, inter, false, ex.w2,
                  ex.w2_scale, ex.w2_factor);
    return ex;
}

}  // namespace

std::unique_ptr<LoadedWeights> load_weights(const RuntimeConfig& cfg, const Schedule& sched,
                                            const gpu::Facts& facts, Stream stream) {
    auto out = std::make_unique<LoadedWeights>();
    out->cfg = cfg.model;
    out->schedule = sched;
    const bool allow_nvfp4_lt =
        facts.has_block_scaled_mma && seppia::kernels::blas::supports_nvfp4_gemm();

    std::vector<std::filesystem::path> extras = cfg.extra_weights;
    const bool has_table_override =
        cfg.host_table_path.has_value() && !cfg.host_table_path->empty();
    if (has_table_override) extras.push_back(*cfg.host_table_path);
    out->backing_bundle = std::make_unique<weights::checkpoint::Bundle>(
        cfg.model_path, extras,
        weights::checkpoint::BundleOptions{.allow_override = has_table_override});
    const weights::checkpoint::Bundle& bundle = *out->backing_bundle;

    const GlobalTensorMap gm = resolve_global_tensors(bundle);
    const int d = out->cfg.hidden;
    const int v = out->cfg.vocab_size;
    const int n_layers = out->cfg.num_layers;
    const auto layer_maps = resolve_layers(bundle, out->cfg, sched);

    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        lora_stack = std::make_unique<lora::Stack>(
            open_adapters(gm, layer_maps, out->cfg, sched, cfg.loras));
        out->active_lora_hash = lora::hash_files(14695981039346656037ULL, cfg.loras);
    }

    cuda::Uploader uploader;
    models::Loader loader(bundle, uploader, out->weight_heap, stream, weights::QuantFormat::bf16,
                          false, allow_nvfp4_lt, lora_stack.get());

    out->embed = load_dense(loader, gm.embed, v, d, false, false, false, nullptr, false, false);
    out->final_norm = load_f32_vec(loader, gm.final_norm, static_cast<std::size_t>(d), 1.0f);
    if (gm.lm_head.weight.empty()) {
        out->lm_head = out->embed;
    } else {
        out->lm_head =
            load_dense(loader, gm.lm_head, v, d, false, false, false, nullptr, false, true);
    }

    const std::vector<std::string> vocab_pieces = load_vocab_pieces(bundle);
    out->layers.resize(static_cast<std::size_t>(n_layers));

    std::vector<LayerExpertMeta> expert_metas(static_cast<std::size_t>(n_layers));
    std::size_t fp8_narrow_saved_bytes = 0;

    int engram_ord = 0;
    const std::size_t n_engram = std::max<std::size_t>(1, sched.engram_layer_ids.size());
    for (int l = 0; l < n_layers; ++l) {
        const bool is_kv_src = sched.is_kv_source(l);
        const bool is_idx_src = sched.is_index_source(l);
        const bool is_eng = sched.is_engram_layer(l);
        const LayerTensorMap& tm = layer_maps[static_cast<std::size_t>(l)];
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];

        const int hc = out->cfg.hc_count;
        const int hc_rows = 2 * hc + hc * hc;
        lw.hc_attn_fn = load_dense(loader, tm.hc_attn_fn, hc_rows, hc * d, true, allow_nvfp4_lt);
        lw.hc_attn_bias =
            load_f32_vec(loader, tm.hc_attn_bias, static_cast<std::size_t>(hc_rows), 0.0f);
        lw.hc_attn_scale = load_hc_scale(loader, tm.hc_attn_scale, hc, 0.01f);
        lw.hc_ffn_fn = load_dense(loader, tm.hc_ffn_fn, hc_rows, hc * d, true, allow_nvfp4_lt);
        lw.hc_ffn_bias =
            load_f32_vec(loader, tm.hc_ffn_bias, static_cast<std::size_t>(hc_rows), 0.0f);
        lw.hc_ffn_scale = load_hc_scale(loader, tm.hc_ffn_scale, hc, 0.01f);

        lw.input_norm = load_f32_vec(loader, tm.input_norm, static_cast<std::size_t>(d), 1.0f);
        lw.post_attn_norm =
            load_f32_vec(loader, tm.post_attn_norm, static_cast<std::size_t>(d), 1.0f);

        lw.wq_a = load_dense(loader, tm.wq_a, out->cfg.q_lora_rank, d, true, allow_nvfp4_lt);
        lw.q_norm = load_f32_vec(loader, tm.q_norm,
                                 static_cast<std::size_t>(out->cfg.q_lora_rank), 1.0f);
        lw.wq_b = load_dense(loader, tm.wq_b, out->cfg.q_heads * out->cfg.head_dim,
                             out->cfg.q_lora_rank, true, allow_nvfp4_lt);
        lw.wkv_a = load_dense(loader, tm.wkv_a, out->cfg.head_dim, d, true, allow_nvfp4_lt);
        lw.kv_norm =
            load_f32_vec(loader, tm.kv_norm, static_cast<std::size_t>(out->cfg.head_dim), 1.0f);
        lw.wo_a = load_dense(loader, tm.wo_a, out->cfg.o_groups * out->cfg.o_lora_rank,
                             (out->cfg.q_heads * out->cfg.head_dim) / out->cfg.o_groups, true,
                             allow_nvfp4_lt);
        lw.wo_b = load_dense(loader, tm.wo_b, d, out->cfg.o_groups * out->cfg.o_lora_rank, true,
                             allow_nvfp4_lt);
        if (!tm.attn_sink.weight.empty()) {
            lw.attn_sink = load_f32_vec(loader, tm.attn_sink,
                                        static_cast<std::size_t>(out->cfg.q_heads), 0.0f);
        }

        if (is_kv_src) {
            if (!tm.compress_kv.weight.empty()) {
                lw.compress_kv =
                    load_dense(loader, tm.compress_kv, out->cfg.head_dim, d, true, allow_nvfp4_lt);
                if (!tm.compress_gate.weight.empty()) {
                    lw.compress_gate_mat = load_dense(loader, tm.compress_gate, out->cfg.head_dim,
                                                      d, true, allow_nvfp4_lt);
                }
            } else {
                lw.compress_gate = load_f32_vec(loader, tm.compress_gate,
                                                static_cast<std::size_t>(out->cfg.head_dim), 0.0f);
            }
            lw.compress_norm = load_f32_vec(loader, tm.compress_norm,
                                            static_cast<std::size_t>(out->cfg.head_dim), 1.0f);
            lw.indexer_wk = load_dense(loader, tm.indexer_wk, out->cfg.indexer_head_dim,
                                       out->cfg.head_dim, true, allow_nvfp4_lt);
            lw.indexer_k_norm_w =
                load_f32_vec(loader, tm.indexer_k_norm_w,
                             static_cast<std::size_t>(out->cfg.indexer_head_dim), 1.0f);
            if (!tm.indexer_k_norm_b.weight.empty()) {
                lw.indexer_k_norm_b =
                    load_f32_vec(loader, tm.indexer_k_norm_b,
                                 static_cast<std::size_t>(out->cfg.indexer_head_dim), 0.0f);
            }
        }
        if (is_kv_src || is_idx_src) {
            lw.indexer_wq =
                load_dense(loader, tm.indexer_wq,
                           out->cfg.indexer_q_heads * out->cfg.indexer_head_dim,
                           out->cfg.q_lora_rank, true, allow_nvfp4_lt, true,
                           &fp8_narrow_saved_bytes);
            lw.indexer_w_proj = load_dense(loader, tm.indexer_w_proj, out->cfg.indexer_q_heads, d,
                                           true, allow_nvfp4_lt);
        }

        const weights::Dense rw = load_dense(loader, tm.router_w, out->cfg.experts, d, true, false,
                                             false, nullptr, true, false);
        lw.router_w = rw.data;
        lw.router_bias =
            load_f32_vec(loader, tm.router_bias, static_cast<std::size_t>(out->cfg.experts), 0.0f);
        lw.router_bias_vl =
            tm.router_bias_vl.weight.empty()
                ? lw.router_bias
                : load_f32_vec(loader, tm.router_bias_vl,
                               static_cast<std::size_t>(out->cfg.experts), 0.0f);
        lw.shared_gate = load_dense(loader, tm.shared_gate, out->cfg.shared_inter_size, d, true,
                                    allow_nvfp4_lt);
        lw.shared_up =
            load_dense(loader, tm.shared_up, out->cfg.shared_inter_size, d, true, allow_nvfp4_lt);
        lw.shared_down =
            load_dense(loader, tm.shared_down, d, out->cfg.shared_inter_size, true, allow_nvfp4_lt);

        if (lora_stack != nullptr) {
            lw.expert_lora = loader.load_experts_lora(l, out->cfg.inter_size, d);
        }

        expert_metas[static_cast<std::size_t>(l)] = inspect_layer_experts(bundle, tm, out->cfg, l);

        if (is_eng && !tm.engram_table_shards.empty()) {
            EngramHashConfig hcfg{};
            hcfg.layer_id = l;
            hcfg.vocab_size = out->cfg.vocab_size;
            hcfg.max_ngram_size =
                out->cfg.ple_ngram_size > 0 ? out->cfg.ple_ngram_size : k_engram_max_ngram;
            hcfg.heads_per_ngram = out->cfg.ple_heads_per_ngram > 0 ? out->cfg.ple_heads_per_ngram
                                                                    : k_engram_heads_per_ngram;
            hcfg.vocab_base =
                out->cfg.ple_vocab_base > 0 ? out->cfg.ple_vocab_base : k_engram_vocab_base;
            hcfg.layer_ordinal = engram_ord++;
            const EngramParams ep = EngramParams::from_bundle(hcfg, bundle, vocab_pieces);
            lw.has_engram =
                load_engram_shards(lw.engram, ep, bundle, tm.engram_table_shards, false);
            if (lw.has_engram && cfg.ple_io != PleIoPreference::mmap) {
                const std::size_t tbl_bytes = lw.engram.table.total_bytes();
                const std::optional<std::size_t> per_table_req =
                    cfg.ple_cache_bytes.has_value()
                        ? std::optional<std::size_t>(*cfg.ple_cache_bytes / n_engram)
                        : std::nullopt;
                const std::size_t cache_bytes = weights::plan_host_table_cache_bytes(
                    tbl_bytes, per_table_req, "engram_cache_clamped", "deepseek_engram");
                (void)lw.engram.table.enable_direct_io(cache_bytes, "engram_cache_alloc_failed");
            }
            lw.engram_gpu.wkv =
                load_dense(loader, tm.engram_wkv, (hc + 1) * d, out->cfg.ple_embed_dim, true,
                           allow_nvfp4_lt, true, &fp8_narrow_saved_bytes);
            if (!tm.engram_gate.weight.empty()) {
                lw.engram_gpu.wg_f32 =
                    load_f32_vec(loader, tm.engram_gate, static_cast<std::size_t>(hc) * d, 1.0f);
            } else {
                const auto qn = read_tensor_f32(bundle, tm.engram_q_norm.weight,
                                                static_cast<std::size_t>(hc) * d);
                const auto kn = read_tensor_f32(bundle, tm.engram_k_norm.weight,
                                                static_cast<std::size_t>(hc) * d);
                std::vector<float> wg(static_cast<std::size_t>(hc) * d, 1.0f);
                for (std::size_t i = 0; i < wg.size(); ++i) {
                    const float qv = i < qn.size() ? qn[i] : 1.0f;
                    const float kv = i < kn.size() ? kn[i] : 1.0f;
                    wg[i] = qv * kv;
                }
                lw.engram_gpu.wg_f32 = loader.upload_f32(wg);
            }
            lw.engram_gpu.hidden = d;
            lw.engram_gpu.hc_count = hc;
            lw.engram_gpu.embed_dim = out->cfg.ple_embed_dim;
            lw.engram_gpu.rms_eps = out->cfg.rms_norm_eps;
        }
    }

    out->has_dspark_weights = native_drafter(bundle, cfg.model) == draft::Kind::dspark;

    std::vector<ExpertLayerSpec> tier_descs;
    tier_descs.reserve(expert_metas.size());
    for (const auto& em : expert_metas) {
        const auto lp = expert_binding(cfg.memory_plan, em.layout, expert_metas.size());
        LayerWeights& lw = out->layers[static_cast<std::size_t>(lp.layer)];
        if (lp.primary_vram_slots == em.layout.experts) {
            lw.experts = load_experts_resident(loader, em, out->cfg.experts, d, out->cfg.inter_size);
            continue;
        }
        ExpertLayerSpec desc{};
        desc.layer = lp.layer;
        desc.experts = em.layout.experts;
        desc.fetch_scratch_slots = lp.fetch_scratch_slots;
        desc.lru_slots = lp.primary_vram_slots;
        desc.ram_slots = lp.ram_slots;
        desc.nvme_slots = lp.nvme_slots;
        desc.plane_count = 2;

        desc.planes[0].stride_bytes = em.layout.plane_strides[0];
        if (em.w1_ti) {
            desc.planes[0].nvme_file = em.w1_ti->mapped;
            desc.planes[0].nvme_offset_bytes = static_cast<std::size_t>(em.w1_ti->file_offset);
            desc.planes[0].nvme_file_hi = em.w3_ti->mapped;
            desc.planes[0].nvme_offset_hi_bytes =
                static_cast<std::size_t>(em.w3_ti->file_offset);
        } else {
            desc.planes[0].nvme_file = em.w13_ti->mapped;
            desc.planes[0].nvme_offset_bytes = static_cast<std::size_t>(em.w13_ti->file_offset);
        }
        desc.planes[1].stride_bytes = em.layout.plane_strides[3];
        desc.planes[1].nvme_file = em.w2_ti->mapped;
        desc.planes[1].nvme_offset_bytes = static_cast<std::size_t>(em.w2_ti->file_offset);

        SEPPIA_CHECK(desc.planes[0].nvme_file && desc.planes[1].nvme_file &&
                         (!em.w1_ti || desc.planes[0].nvme_file_hi),
                     "deepseek: missing mapped expert planes");
        lw.expert_tier_index = checked::narrow<int>(tier_descs.size());
        lw.experts_offloaded = true;
        tier_descs.push_back(desc);
    }

    loader.flush();
    loader.release_scratch();
    cuda::sync_setup(stream);

    if (!tier_descs.empty()) {
        int active_dev = 0;
        CUDA_CHECK(cudaGetDevice(&active_dev));
        out->expert_tier = std::make_unique<ExpertTier>();
        out->expert_tier->init(active_dev, tier_descs, cfg.memory_plan.expert_ram_bytes, 0xD541ULL,
                               stream);
        out->has_offloaded_experts = true;
        out->supports_in_graph_experts = out->expert_tier->supports_in_graph_fill();

        std::vector<int32_t> init_ids(static_cast<std::size_t>(out->cfg.experts));
        std::iota(init_ids.begin(), init_ids.end(), 0);
        for (std::size_t ti = 0; ti < tier_descs.size(); ++ti) {
            const int l = tier_descs[ti].layer;
            LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];
            const LayerExpertMeta& em = expert_metas[static_cast<std::size_t>(l)];
            lw.experts.gate_up = weights::GateUpLayout::split;
            lw.experts.w13_format = em.w13_fmt;
            lw.experts.w2_format = em.w2_fmt;
            lw.experts.w13 = out->expert_tier->plane_gpu_base(ti, 0);
            lw.experts.w2 = out->expert_tier->plane_gpu_base(ti, 1);
            lw.moe_cache = out->expert_tier->table(ti);
            lw.experts_in_graph_cache = out->supports_in_graph_experts && lw.moe_cache.is_backed();

            if (tier_descs[ti].ram_slots > 0) {
                const int r_cnt = tier_descs[ti].ram_slots;
                out->expert_tier->seed_ram_from_nvme(
                    ti, std::span<const int32_t>(init_ids.data(), static_cast<std::size_t>(r_cnt)));
            }
            if (lw.experts_in_graph_cache) {
                seppia::kernels::moe::cache::seed(lw.moe_cache, stream);
            } else {
                const int v_cnt = tier_descs[ti].fetch_scratch_slots + tier_descs[ti].lru_slots;
                out->expert_tier->seed_lru_experts(
                    ti, std::span<const int32_t>(init_ids.data(), static_cast<std::size_t>(v_cnt)),
                    stream);
            }
        }

        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "deepseek: expert tiers active (%zu layers, fp8 narrow saved %.1f MiB)",
                      tier_descs.size(), static_cast<double>(fp8_narrow_saved_bytes) / k_mib_bytes);
        log::info(msg);
    }

    if (fp8_narrow_saved_bytes > 0 && !out->has_offloaded_experts) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "deepseek: lossless FP8 narrowing saved %.1f MiB VRAM (resident=%.2f GiB)",
                      static_cast<double>(fp8_narrow_saved_bytes) / k_mib_bytes,
                      static_cast<double>(out->resident_vram_bytes()) / k_gib_bytes);
        log::info(msg);
    }

    if (lora_stack != nullptr) {
        lora::verify_all_applied(*lora_stack, loader.lora_applied_targets(),
                                 "deepseek::load_weights");
    }

    out->resolved_policy = weights::resolve_loaded_policy(
        cfg.policy, out->layers.size(), out->embed.format, out->lm_head.format, false,
        [&](std::size_t i) {
            const LayerWeights& lw = out->layers[i];
            weights::ResolvedLayerFormats f{};
            if (lw.wq_a.data != nullptr) f.wproj = lw.wq_a.format;
            if (lw.wo_b.data != nullptr) f.wo = lw.wo_b.format;
            if (lw.experts.w13 != nullptr || lw.experts_offloaded) {
                f.w13 = lw.experts.w13_format;
                f.w2 = lw.experts.w2_format;
            }
            return f;
        });

    cuda::sync_setup(stream);
    return out;
}

}  // namespace seppia::models::deepseek
