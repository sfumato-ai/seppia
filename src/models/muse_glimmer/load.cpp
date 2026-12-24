#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/uploader.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/qcache.h"
#include "models/common/stage.h"
#include "models/common/weight_layout.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/probe.h"
#include "seppia/vram.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;
constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;
constexpr std::size_t k_tight_vram_headroom_bytes = std::size_t{1024} << 20;
constexpr uint64_t k_fnv_offset = 14695981039346656037ULL;
constexpr uint64_t k_fnv_prime = 1099511628211ULL;

uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= k_fnv_prime;
    return h;
}

uint64_t hash_string(uint64_t h, std::string_view s) noexcept {
    for (unsigned char c : s) h = hash_mix(h, c);
    return hash_mix(h, 0xffu);
}

std::size_t dense_data_bytes(weights::DenseFormat fmt, int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "muse_glimmer::load: invalid dense matrix shape");
    if (fmt == weights::DenseFormat::nvfp4) {
        SEPPIA_CHECK((cols % 16) == 0, "muse_glimmer::load: nvfp4 requires cols % 16 == 0");
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
    }
    const weights::FormatSpec sp = weights::dense_spec(fmt);
    SEPPIA_CHECK(sp.qk > 0 && sp.block_bytes > 0 && (cols % sp.qk) == 0,
                 "muse_glimmer::load: invalid dense format/cols");
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / sp.qk) * sp.block_bytes;
}

class Loader {
  public:
    const WeightNames sources;

    Loader(const checkpoint::Bundle& bundle, const ArchParams& arch, const RuntimeConfig& cfg,
           cuda::Heap& heap, Stream stream)
        : sources(bundle, arch),
          bundle_(bundle),
          arch_(arch),
          cfg_(cfg),
          heap_(heap),
          stream_(stream),
          allow_s8tc_(cfg.facts.cc_major >= 8) {}

    std::optional<model::ModelOptNvfp4Names> find_modelopt_nvfp4(std::string_view weight_name) const {
        if (sources.gguf) return std::nullopt;
        const std::string_view stem = lora::strip_weight_suffix(weight_name);
        return model::detect_modelopt_nvfp4(bundle_, stem);
    }

    std::optional<model::CtNvfp4Names> find_ct_nvfp4(std::string_view weight_name) const {
        if (sources.gguf) return std::nullopt;
        const std::string_view stem = lora::strip_weight_suffix(weight_name);
        return model::detect_ct_nvfp4(bundle_, stem);
    }

    bool can_fuse_parts(std::span<const std::string> names, bool check_input_scale) const {
        if (!muse_glimmer::can_fuse_parts(bundle_, names, check_input_scale)) return false;
        if (sources.gguf) return true;
        const checkpoint::TensorInfo* t0 = bundle_.find(names[0]);
        if (t0 == nullptr || t0->storage != weights::Storage::fp8_e4m3) return true;
        const std::string stem0(lora::strip_weight_suffix(names[0]));
        const bool is_block0 = bundle_.contains(stem0 + ".weight_scale_inv");
        const bool is_row0 = !is_block0 && bundle_.contains(stem0 + ".weight_scale");
        if (!is_block0 && !is_row0) return false;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const checkpoint::TensorInfo* ti = bundle_.find(names[i]);
            if (ti == nullptr || ti->storage != weights::Storage::fp8_e4m3) return false;
            const std::string si(lora::strip_weight_suffix(names[i]));
            const bool is_block = bundle_.contains(si + ".weight_scale_inv");
            const bool is_row = !is_block && bundle_.contains(si + ".weight_scale");
            if (is_block != is_block0 || is_row != is_row0) return false;
            if (is_block0 && lora_ == nullptr) {
                if (ti->shape.size() != 2 || (ti->shape[0] % 128) != 0 || (ti->shape[1] % 128) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    void init_lora() {
        if (!cfg_.loras.empty()) {
            lora_ = std::make_unique<lora::Stack>(open_adapters(arch_, sources, cfg_.loras));
        }
    }

    float* load_norm_f32(std::string_view name, int expected_elems, bool add_one) {
        const auto vals = model::read_norm_f32(bundle_, name, expected_elems, add_one);
        const auto planes = model::vector_planes<float>(vals.size());
        auto* dst = static_cast<float*>(planes.bind(heap_).data);
        CUDA_CHECK(cudaMemcpyAsync(dst, vals.data(), planes.data_bytes, cudaMemcpyHostToDevice, stream_));
        cuda::sync_setup(stream_);
        return dst;
    }

    void set_preswizzle_nvfp4_scales(bool enabled) noexcept { preswizzle_nvfp4_scales_ = enabled; }

    weights::Dense load_dense_stacked(std::span<const std::string> names,
                                      std::span<const int> part_rows, int cols,
                                      std::string_view lora_key, weights::Nvfp4ActMode nvfp4_act,
                                      bool allow_s8tc,
                                      std::optional<weights::DenseFormat> policy_target) {
        SEPPIA_CHECK(names.size() == part_rows.size() && !names.empty(),
                     "muse_glimmer::load: invalid stacked dense parts");
        int total_rows = 0;
        for (int r : part_rows) total_rows = model::add_matrix_rows(total_rows, r);

        const bool has_lora_target =
            lora_ != nullptr && !lora_key.empty() &&
            lora::has_entries(*lora_, lora::Apply::fold, lora_key);

        auto dequant_nvfp4_and_fold_lora =
            [&](std::size_t total_w_bytes, std::size_t total_s_bytes, float global_scale,
                const auto& fetch_part) -> weights::Dense {
            const std::size_t w_a = math::align_up(total_w_bytes, k_align);
            const std::size_t s_a = math::align_up(total_s_bytes, k_align);
            auto* raw_base = static_cast<std::byte*>(ensure_stage(raw_stage_, w_a + s_a));
            std::size_t w_off = 0;
            std::size_t s_off = 0;
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(names.size() * 2u);
            for (std::size_t i = 0; i < names.size(); ++i) {
                const auto [tw_name, ts_name] = fetch_part(names[i]);
                const checkpoint::TensorInfo& tw = bundle_.require(tw_name);
                const checkpoint::TensorInfo& ts = bundle_.require(ts_name);
                const std::size_t pw =
                    dense_data_bytes(weights::DenseFormat::nvfp4, part_rows[i], cols);
                const std::size_t ps =
                    static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols / 16);
                SEPPIA_CHECK(tw.bytes == pw && ts.bytes == ps,
                             "muse_glimmer::load: NVFP4 size mismatch for " + names[i]);
                slices.push_back(make_upload_slice(tw, raw_base + w_off));
                slices.push_back(make_upload_slice(ts, raw_base + w_a + s_off));
                w_off += pw;
                s_off += ps;
            }
            uploader_.upload(slices, stream_);
            const std::size_t bf16_b =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) *
                sizeof(uint16_t);
            void* dst = heap_.alloc(bf16_b, k_align);
            weights::Dense src{};
            src.data = raw_base;
            src.scales = raw_base + w_a;
            src.rows = total_rows;
            src.cols = cols;
            src.format = weights::DenseFormat::nvfp4;
            src.global_scale = global_scale;
            kernels::dense::dequant_rows(src, dst, stream_);
            cuda::sync_setup(stream_);
            fold_lora_bf16(lora_key, dst, total_rows, cols);
            weights::Dense out{};
            out.data = dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = weights::DenseFormat::bf16;
            record_format(weights::DenseFormat::bf16);
            return out;
        };

        if (const auto m0 = find_modelopt_nvfp4(names[0]); m0.has_value()) {
            const std::size_t total_w_bytes =
                dense_data_bytes(weights::DenseFormat::nvfp4, total_rows, cols);
            const std::size_t total_s_bytes =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 16);
            const float scale_2 = model::read_scalar_f32(bundle_, m0->weight_scale_2);
            SEPPIA_CHECK(scale_2 > 0.0f,
                         "muse_glimmer::load: weight_scale_2 must be positive for " +
                             m0->weight_scale_2);
            if (has_lora_target) {
                return dequant_nvfp4_and_fold_lora(
                    total_w_bytes, total_s_bytes, scale_2,
                    [&](const std::string& nm) -> std::pair<std::string, std::string> {
                        const auto mi = find_modelopt_nvfp4(nm);
                        SEPPIA_CHECK(mi.has_value(),
                                     "muse_glimmer::load: missing ModelOpt NVFP4 part " + nm);
                        return {mi->weight, mi->weight_scale};
                    });
            }
            void* w_dst = heap_.alloc(total_w_bytes, k_align);
            void* s_dst = heap_.alloc(total_s_bytes, k_align);
            float act_scale = 0.0f;
            if (nvfp4_act == weights::Nvfp4ActMode::auto_pick && !m0->input_scale.empty()) {
                act_scale = model::read_scalar_f32(bundle_, m0->input_scale);
                SEPPIA_CHECK(act_scale > 0.0f,
                             "muse_glimmer::load: input_scale must be positive for " +
                                 m0->input_scale);
            }
            std::size_t w_off = 0;
            std::size_t s_off = 0;
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(names.size() * 2u);
            for (std::size_t i = 0; i < names.size(); ++i) {
                const auto mi = find_modelopt_nvfp4(names[i]);
                SEPPIA_CHECK(mi.has_value(),
                             "muse_glimmer::load: missing ModelOpt NVFP4 part " + names[i]);
                const checkpoint::TensorInfo& tw = bundle_.require(mi->weight);
                const checkpoint::TensorInfo& ts = bundle_.require(mi->weight_scale);
                const std::size_t pw =
                    dense_data_bytes(weights::DenseFormat::nvfp4, part_rows[i], cols);
                const std::size_t ps =
                    static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols / 16);
                SEPPIA_CHECK(tw.bytes == pw && ts.bytes == ps,
                             "muse_glimmer::load: NVFP4 size mismatch for " + names[i]);
                slices.push_back(make_upload_slice(tw, static_cast<std::byte*>(w_dst) + w_off));
                slices.push_back(make_upload_slice(ts, static_cast<std::byte*>(s_dst) + s_off));
                w_off += pw;
                s_off += ps;
            }
            uploader_.upload(slices, stream_);
            weights::Dense out{};
            out.data = w_dst;
            out.scales = s_dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = weights::DenseFormat::nvfp4;
            out.global_scale = scale_2;
            out.nvfp4_act_mode = (nvfp4_act == weights::Nvfp4ActMode::a16_only)
                                     ? weights::Nvfp4ActMode::a16_only
                                     : weights::Nvfp4ActMode::auto_pick;
            out.act_scale = act_scale;
            if (preswizzle_nvfp4_scales_ &&
                out.nvfp4_act_mode == weights::Nvfp4ActMode::auto_pick && out.act_scale > 0.0f &&
                (total_rows % 16) == 0 && (cols % 32) == 0) {
                const std::size_t swz_bytes =
                    kernels::dense::nvfp4_swizzled_scale_bytes(total_rows, cols);
                void* swz_dst = heap_.alloc(swz_bytes, k_align);
                kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(s_dst),
                                                           total_rows, cols,
                                                           static_cast<uint8_t*>(swz_dst), stream_);
                out.swizzled_scales = swz_dst;
            }
            record_format(weights::DenseFormat::nvfp4);
            return out;
        }

        if (const auto c0 = find_ct_nvfp4(names[0]); c0.has_value()) {
            const std::size_t total_w_bytes =
                dense_data_bytes(weights::DenseFormat::nvfp4, total_rows, cols);
            const std::size_t total_s_bytes =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 16);
            const float gs = model::read_scalar_f32(bundle_, c0->weight_global_scale);
            SEPPIA_CHECK(gs > 0.0f, "muse_glimmer::load: invalid CT weight_global_scale");
            if (has_lora_target) {
                return dequant_nvfp4_and_fold_lora(
                    total_w_bytes, total_s_bytes, 1.0f / gs,
                    [&](const std::string& nm) -> std::pair<std::string, std::string> {
                        const auto ci = find_ct_nvfp4(nm);
                        SEPPIA_CHECK(ci.has_value(),
                                     "muse_glimmer::load: missing CT-NVFP4 part " + nm);
                        return {ci->weight_packed, ci->weight_scale};
                    });
            }
            void* w_dst = heap_.alloc(total_w_bytes, k_align);
            void* s_dst = heap_.alloc(total_s_bytes, k_align);
            std::size_t w_off = 0;
            std::size_t s_off = 0;
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(names.size() * 2u);
            for (std::size_t i = 0; i < names.size(); ++i) {
                const auto ci = find_ct_nvfp4(names[i]);
                SEPPIA_CHECK(ci.has_value(),
                             "muse_glimmer::load: missing CT-NVFP4 part " + names[i]);
                const checkpoint::TensorInfo& tw = bundle_.require(ci->weight_packed);
                const checkpoint::TensorInfo& ts = bundle_.require(ci->weight_scale);
                const std::size_t pw =
                    dense_data_bytes(weights::DenseFormat::nvfp4, part_rows[i], cols);
                const std::size_t ps =
                    static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols / 16);
                SEPPIA_CHECK(tw.bytes == pw && ts.bytes == ps,
                             "muse_glimmer::load: CT-NVFP4 size mismatch for " + names[i]);
                slices.push_back(make_upload_slice(tw, static_cast<std::byte*>(w_dst) + w_off));
                slices.push_back(make_upload_slice(ts, static_cast<std::byte*>(s_dst) + s_off));
                w_off += pw;
                s_off += ps;
            }
            uploader_.upload(slices, stream_);
            weights::Dense out{};
            out.data = w_dst;
            out.scales = s_dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = weights::DenseFormat::nvfp4;
            out.global_scale = 1.0f / gs;
            out.nvfp4_act_mode = nvfp4_act;
            record_format(weights::DenseFormat::nvfp4);
            return out;
        }

        const checkpoint::TensorInfo& t0 = bundle_.require(names[0]);
        if (!sources.gguf && t0.storage == weights::Storage::fp8_e4m3) {
            const std::string stem0(lora::strip_weight_suffix(names[0]));
            const bool is_block = bundle_.contains(stem0 + ".weight_scale_inv");
            const bool is_row = !is_block && bundle_.contains(stem0 + ".weight_scale");
            SEPPIA_CHECK(is_block || is_row,
                         "muse_glimmer::load: missing FP8 scale tensor for " + names[0]);
            if (has_lora_target) {
                const std::size_t bf16_b =
                    static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) *
                    sizeof(uint16_t);
                void* dst = heap_.alloc(bf16_b, k_align);
                std::size_t dst_row_off = 0;
                for (std::size_t i = 0; i < names.size(); ++i) {
                    const checkpoint::TensorInfo& ti = bundle_.require(names[i]);
                    const std::string si(lora::strip_weight_suffix(names[i]));
                    const std::size_t p_elems =
                        static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols);
                    std::vector<float> scales = bundle_.read_f32(
                        is_block ? (si + ".weight_scale_inv") : (si + ".weight_scale"));
                    if (!is_block && scales.size() == 1u) {
                        scales.assign(static_cast<std::size_t>(part_rows[i]), scales[0]);
                    }
                    const std::size_t expect_scales =
                        is_block ? (static_cast<std::size_t>(math::ceil_div(part_rows[i], 128)) *
                                    static_cast<std::size_t>(math::ceil_div(cols, 128)))
                                 : static_cast<std::size_t>(part_rows[i]);
                    SEPPIA_CHECK(ti.bytes == p_elems && scales.size() == expect_scales,
                                 "muse_glimmer::load: FP8 LoRA base size mismatch for " + names[i]);
                    const std::size_t w_a = math::align_up(ti.bytes, k_align);
                    const std::size_t s_b = scales.size() * sizeof(float);
                    const std::size_t s_a = math::align_up(s_b, k_align);
                    auto* raw_base = static_cast<std::byte*>(ensure_stage(raw_stage_, w_a + s_a));
                    const cuda::UploadSlice sl = make_upload_slice(ti, raw_base);
                    uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                    CUDA_CHECK(cudaMemcpyAsync(raw_base + w_a, scales.data(), s_b,
                                               cudaMemcpyHostToDevice, stream_));
                    const weights::Dense src{
                        raw_base,
                        raw_base + w_a,
                        nullptr,
                        nullptr,
                        part_rows[i],
                        cols,
                        0,
                        is_block ? weights::DenseFormat::fp8_block : weights::DenseFormat::fp8,
                    };
                    kernels::dense::dequant_rows(
                        src,
                        static_cast<std::byte*>(dst) +
                            dst_row_off * static_cast<std::size_t>(cols) * sizeof(uint16_t),
                        stream_);
                    dst_row_off += static_cast<std::size_t>(part_rows[i]);
                }
                cuda::sync_setup(stream_);
                fold_lora_bf16(lora_key, dst, total_rows, cols);
                weights::Dense out{};
                out.data = dst;
                out.rows = total_rows;
                out.cols = cols;
                out.format = weights::DenseFormat::bf16;
                record_format(weights::DenseFormat::bf16);
                return out;
            }

            if (is_block && names.size() > 1u) {
                SEPPIA_CHECK((cols % 128) == 0,
                             "muse_glimmer::load: stacked fp8_block requires cols % 128 == 0");
                for (int pr : part_rows) {
                    SEPPIA_CHECK(
                        (pr % 128) == 0,
                        "muse_glimmer::load: stacked fp8_block requires part_rows % 128 == 0");
                }
            }
            const std::size_t total_w_bytes =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
            const std::size_t total_scales =
                is_block ? (static_cast<std::size_t>(math::ceil_div(total_rows, 128)) *
                            static_cast<std::size_t>(math::ceil_div(cols, 128)))
                         : static_cast<std::size_t>(total_rows);
            void* w_dst = heap_.alloc(total_w_bytes, k_align);
            void* s_dst = heap_.alloc(total_scales * sizeof(float), k_align);

            std::size_t w_off = 0;
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(names.size());
            std::vector<float> all_scales;
            all_scales.reserve(total_scales);
            for (std::size_t i = 0; i < names.size(); ++i) {
                const checkpoint::TensorInfo& ti = bundle_.require(names[i]);
                const std::string si(lora::strip_weight_suffix(names[i]));
                const std::size_t p_elems =
                    static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols);
                std::vector<float> scales = bundle_.read_f32(
                    is_block ? (si + ".weight_scale_inv") : (si + ".weight_scale"));
                if (!is_block && scales.size() == 1u) {
                    scales.assign(static_cast<std::size_t>(part_rows[i]), scales[0]);
                }
                const std::size_t expect_scales =
                    is_block ? (static_cast<std::size_t>(math::ceil_div(part_rows[i], 128)) *
                                static_cast<std::size_t>(math::ceil_div(cols, 128)))
                             : static_cast<std::size_t>(part_rows[i]);
                SEPPIA_CHECK(ti.bytes == p_elems && scales.size() == expect_scales,
                             "muse_glimmer::load: FP8 tensor/scale size mismatch for " + names[i]);
                slices.push_back(make_upload_slice(ti, static_cast<std::byte*>(w_dst) + w_off));
                all_scales.insert(all_scales.end(), scales.begin(), scales.end());
                w_off += p_elems;
            }
            SEPPIA_CHECK(all_scales.size() == total_scales,
                         "muse_glimmer::load: FP8 scale total mismatch for " + names[0]);
            uploader_.upload(slices, stream_);
            CUDA_CHECK(cudaMemcpyAsync(s_dst, all_scales.data(), total_scales * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_));
            cuda::sync_setup(stream_);
            const weights::DenseFormat fmt =
                is_block ? weights::DenseFormat::fp8_block : weights::DenseFormat::fp8;
            weights::Dense out{};
            out.data = w_dst;
            out.scales = s_dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = fmt;
            record_format(fmt);
            return out;
        }
        if (t0.storage == weights::Storage::nvfp4_ggml) {
            SEPPIA_CHECK(!has_lora_target,
                         "muse_glimmer::load: LoRA folding onto GGUF NVFP4 weights is not "
                         "supported (" +
                             std::string(lora_key) + ")");
            std::vector<model::TensorUploadPart> parts;
            parts.reserve(names.size());
            for (std::size_t i = 0; i < names.size(); ++i) {
                parts.push_back(model::TensorUploadPart{&bundle_.require(names[i]), part_rows[i]});
            }
            std::vector<std::byte> raw_scratch;
            weights::Dense out = model::upload_gguf_nvfp4_dense_parts(
                bundle_, parts, total_rows, cols,
                [this](std::size_t bytes) { return heap_.alloc(bytes, k_align); }, uploader_,
                stream_, raw_scratch);
            out.nvfp4_act_mode = nvfp4_act;
            record_format(weights::DenseFormat::nvfp4);
            return out;
        }
        if (!weights::is_float_storage(t0.storage)) {
            const auto fmt_opt = model::storage_to_dense(t0.storage);
            SEPPIA_CHECK(fmt_opt.has_value(),
                         "muse_glimmer::load: unsupported quantized dense format for " + names[0]);
            const weights::DenseFormat fmt = *fmt_opt;
            if (has_lora_target) {
                SEPPIA_CHECK(
                    fmt == weights::DenseFormat::q8_0 || fmt == weights::DenseFormat::q4_k ||
                        fmt == weights::DenseFormat::q6_k || fmt == weights::DenseFormat::q4_0,
                    "muse_glimmer::load: LoRA folding unsupported for format on " +
                        std::string(lora_key));
                return load_lora_folded_quant(names, part_rows, total_rows, cols, fmt, lora_key);
            }
            const std::size_t total_raw = dense_data_bytes(fmt, total_rows, cols);
            const bool do_s8tc =
                allow_s8tc && allow_s8tc_ &&
                kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols) > 0;
            if (do_s8tc) {
                const std::size_t s8tc_b =
                    kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols);
                const std::vector<model::TensorUploadPart> parts =
                    build_upload_parts(names, part_rows, cols, fmt);
                void* dst = heap_.alloc(s8tc_b, k_align);
                model::upload_repack_s8tc_chunked(parts, total_rows, cols, fmt, dst, uploader_,
                                                  stream_);
                weights::Dense out{};
                out.data = dst;
                out.rows = total_rows;
                out.cols = cols;
                out.format = fmt;
                out.layout = weights::DenseLayout::s8tc_16x32;
                record_format(fmt);
                return out;
            }
            if (fmt == weights::DenseFormat::q8_0) {
                const auto parts = build_upload_parts(names, part_rows, cols, fmt);
                const auto dst = model::split_q8_planes(total_rows, cols).bind(heap_);
                model::upload_split_q8_0_chunked(parts, total_rows, cols, dst.data, dst.scales,
                                                 uploader_, stream_);
                record_format(fmt);
                return weights::Dense{dst.data, dst.scales, nullptr, nullptr, total_rows, cols, 0,
                                      fmt};
            }
            void* dst = heap_.alloc(total_raw, k_align);
            upload_parts_raw(names, part_rows, cols, fmt, static_cast<std::byte*>(dst));
            weights::Dense out{};
            out.data = dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = fmt;
            record_format(fmt);
            return out;
        }

        const weights::DenseFormat dst_fmt =
            policy_target.value_or(weights::DenseFormat::bf16);
        const std::size_t bf16_bytes =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) *
            sizeof(uint16_t);
        if (dst_fmt == weights::DenseFormat::bf16) {
            void* dst = heap_.alloc(bf16_bytes, k_align);
            upload_parts_as_bf16(names, part_rows, cols, dst);
            if (has_lora_target) fold_lora_bf16(lora_key, dst, total_rows, cols);
            weights::Dense out{};
            out.data = dst;
            out.rows = total_rows;
            out.cols = cols;
            out.format = weights::DenseFormat::bf16;
            record_format(weights::DenseFormat::bf16);
            return out;
        }

        SEPPIA_CHECK(dst_fmt == weights::DenseFormat::fp8 || dst_fmt == weights::DenseFormat::int8,
                     "muse_glimmer::load: unsupported target dense policy format");
        void* stage = ensure_stage(raw_stage_, bf16_bytes);
        upload_parts_as_bf16(names, part_rows, cols, stage);
        if (has_lora_target) fold_lora_bf16(lora_key, stage, total_rows, cols);
        const auto dst = model::row_quant_planes(total_rows, cols).bind(heap_);
        const auto out = model::quantize_dense_rows(stage, dst_fmt, total_rows, cols, dst, stream_);
        cuda::sync_setup(stream_);
        record_format(dst_fmt);
        return out;
    }

    void load_embedding(Weights& out_w, std::size_t remaining_model_bytes) {
        const std::string name =
            sources.resolve("model.language_model.embed_tokens.weight", "token_embd.weight");
        const int rows = arch_.vocab_size;
        const int cols = arch_.hidden;

        const bool has_lora_embed =
            lora_ != nullptr && lora::has_entries(*lora_, lora::Apply::fold, "embed_tokens");

        std::size_t embed_bytes = 0;
        const auto m_nvfp4 = find_modelopt_nvfp4(name);
        const auto c_nvfp4 = find_ct_nvfp4(name);
        if (m_nvfp4.has_value()) {
            embed_bytes = dense_data_bytes(weights::DenseFormat::nvfp4, rows, cols) +
                          static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        } else if (c_nvfp4.has_value()) {
            embed_bytes = dense_data_bytes(weights::DenseFormat::nvfp4, rows, cols) +
                          static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        } else {
            const checkpoint::TensorInfo& ti = bundle_.require(name);
            if (!weights::is_float_storage(ti.storage)) {
                embed_bytes = ti.bytes;
            } else {
                embed_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                              sizeof(uint16_t);
            }
        }

        bool place_on_host = cfg_.policy.is_embed_host;
        if (!place_on_host && !has_lora_embed) {
            const std::size_t usable_vram =
                cuda::available_vram_above_floor(-1, cfg_.vram_floor_bytes);
            if (usable_vram > 0 &&
                embed_bytes + remaining_model_bytes + k_tight_vram_headroom_bytes > usable_vram &&
                remaining_model_bytes + (std::size_t{256} << 20) <= usable_vram) {
                place_on_host = true;
                perf::state().note(
                    "embed_host_auto",
                    "muse_glimmer: auto-mapped token_embd to host UVA for tight VRAM");
            }
        }

        if (!place_on_host) {
            const std::array<std::string, 1> names{name};
            const std::array<int, 1> part_rows{rows};
            out_w.embed = load_dense_stacked(names, part_rows, cols, "embed_tokens",
                                             weights::Nvfp4ActMode::a16_only, false,
                                             weights::DenseFormat::bf16);
            out_w.embed_on_host = false;
            out_w.embed_uva_mapped = false;
            return;
        }

        SEPPIA_CHECK(!has_lora_embed,
                     "muse_glimmer::load: LoRA folding onto host-mapped embed_tokens is unsupported");

        if (m_nvfp4.has_value() || c_nvfp4.has_value()) {
            const std::size_t w_b = dense_data_bytes(weights::DenseFormat::nvfp4, rows, cols);
            const std::size_t s_b =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
            const std::size_t s_off = math::align_up(w_b, k_align);
            const std::size_t total_b = s_off + s_b;
            if (auto mapped = cuda::try_map(total_b)) {
                auto* hp = static_cast<std::byte*>(mapped->data());
                auto* dp = static_cast<std::byte*>(mapped->device_ptr());
                if (m_nvfp4.has_value()) {
                    bundle_.read_bytes(m_nvfp4->weight, hp, w_b);
                    bundle_.read_bytes(m_nvfp4->weight_scale, hp + s_off, s_b);
                    out_w.embed.global_scale =
                        model::read_scalar_f32(bundle_, m_nvfp4->weight_scale_2);
                } else {
                    bundle_.read_bytes(c_nvfp4->weight_packed, hp, w_b);
                    bundle_.read_bytes(c_nvfp4->weight_scale, hp + s_off, s_b);
                    out_w.embed.global_scale =
                        1.0f / model::read_scalar_f32(bundle_, c_nvfp4->weight_global_scale);
                }
                out_w.embed_mapped = std::move(*mapped);
                out_w.embed.data = dp;
                out_w.embed.scales = dp + s_off;
                out_w.embed.rows = rows;
                out_w.embed.cols = cols;
                out_w.embed.format = weights::DenseFormat::nvfp4;
                out_w.embed.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
                out_w.embed_on_host = false;
                out_w.embed_uva_mapped = true;
                return;
            }
        }

        const checkpoint::TensorInfo& ti = bundle_.require(name);
        if (!weights::is_float_storage(ti.storage)) {
            const auto fmt_opt = model::storage_to_dense(ti.storage);
            SEPPIA_CHECK(fmt_opt.has_value(),
                         "muse_glimmer::load: unsupported quantized embed format");
            const weights::DenseFormat fmt = *fmt_opt;
            if (fmt != weights::DenseFormat::q8_0) {
                if (auto mapped = cuda::try_map(ti.bytes)) {
                    bundle_.read_bytes(ti.name, mapped->data(), ti.bytes);
                    out_w.embed_mapped = std::move(*mapped);
                    out_w.embed.data = out_w.embed_mapped.device_ptr();
                    out_w.embed.rows = rows;
                    out_w.embed.cols = cols;
                    out_w.embed.format = fmt;
                    out_w.embed_on_host = false;
                    out_w.embed_uva_mapped = true;
                    return;
                }
            }
        }

        const std::size_t bf16_bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
        auto fill_host_bf16 = [&](void* dst_host) {
            if (!weights::is_float_storage(ti.storage)) {
                const auto fmt_opt = model::storage_to_dense(ti.storage);
                SEPPIA_CHECK(fmt_opt.has_value(),
                             "muse_glimmer::load: unsupported quantized embed format");
                const weights::DenseFormat fmt = *fmt_opt;
                const int chunk_rows = 4096;
                const std::size_t raw_row_b = dense_data_bytes(fmt, 1, cols);
                cuda::DeviceBuffer dev_raw(static_cast<std::size_t>(chunk_rows) * raw_row_b);
                cuda::DeviceBuffer dev_bf16(static_cast<std::size_t>(chunk_rows) *
                                            static_cast<std::size_t>(cols) * sizeof(uint16_t));
                std::vector<std::byte> raw_all(ti.bytes);
                bundle_.read_bytes(ti.name, raw_all.data(), raw_all.size());
                for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
                    const int cr = std::min(chunk_rows, rows - r0);
                    const std::size_t cb = static_cast<std::size_t>(cr) * raw_row_b;
                    CUDA_CHECK(cudaMemcpyAsync(
                        dev_raw.data(), raw_all.data() + static_cast<std::size_t>(r0) * raw_row_b,
                        cb, cudaMemcpyHostToDevice, stream_));
                    weights::Dense src{dev_raw.data(), nullptr, nullptr, nullptr, cr, cols, 0, fmt};
                    kernels::dense::dequant_rows(src, dev_bf16.data(), stream_);
                    const std::size_t out_b =
                        static_cast<std::size_t>(cr) * static_cast<std::size_t>(cols) *
                        sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(dst_host) +
                            static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols) *
                                sizeof(uint16_t),
                        dev_bf16.data(), out_b, cudaMemcpyDeviceToHost, stream_));
                    cuda::sync_setup(stream_);
                }
            } else if (ti.storage == weights::Storage::bf16) {
                bundle_.read_bytes(ti.name, dst_host, bf16_bytes);
            } else {
                const std::vector<float> vals = model::read_tensor_f32(bundle_, ti);
                auto* dst16 = static_cast<uint16_t*>(dst_host);
                for (std::size_t i = 0; i < vals.size(); ++i) dst16[i] = f32_to_bf16(vals[i]);
            }
        };

        if (auto mapped = cuda::try_map(bf16_bytes)) {
            fill_host_bf16(mapped->data());
            out_w.embed_mapped = std::move(*mapped);
            out_w.embed = weights::Dense{out_w.embed_mapped.device_ptr(), nullptr, nullptr, nullptr,
                                         rows, cols, 0, weights::DenseFormat::bf16};
            out_w.embed_on_host = false;
            out_w.embed_uva_mapped = true;
            return;
        }
        auto pinned = cuda::try_pin(bf16_bytes);
        SEPPIA_CHECK(pinned.has_value(),
                     "muse_glimmer::load: failed to allocate host pinned buffer for embed_tokens");
        fill_host_bf16(pinned->data());
        perf::state().note("embed_host_unmapped",
                           "muse_glimmer: embed_tokens fell back from UVA to pinned host staging");
        out_w.embed_pinned = std::move(*pinned);
        out_w.embed = weights::Dense{out_w.embed_pinned.data(), nullptr, nullptr, nullptr, rows,
                                     cols, 0, weights::DenseFormat::bf16};
        out_w.embed_on_host = true;
        out_w.embed_uva_mapped = false;
    }

    std::size_t estimate_non_embed_vram_bytes() const {
        std::size_t total = 0;
        const auto add_tensor_bytes = [&](std::string_view name, int rows, int cols) {
            if (const auto m = find_modelopt_nvfp4(name); m.has_value()) {
                total += dense_data_bytes(weights::DenseFormat::nvfp4, rows, cols) +
                         static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
                return;
            }
            if (const auto c = find_ct_nvfp4(name); c.has_value()) {
                total += dense_data_bytes(weights::DenseFormat::nvfp4, rows, cols) +
                         static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
                return;
            }
            if (const checkpoint::TensorInfo* ti = bundle_.find(name); ti != nullptr) {
                total += ti->bytes;
                if (!sources.gguf && ti->storage == weights::Storage::fp8_e4m3) {
                    const std::string stem(lora::strip_weight_suffix(name));
                    if (bundle_.contains(stem + ".weight_scale_inv")) {
                        total += static_cast<std::size_t>(math::ceil_div(rows, 128)) *
                                 static_cast<std::size_t>(math::ceil_div(cols, 128)) *
                                 sizeof(float);
                    } else if (bundle_.contains(stem + ".weight_scale")) {
                        total += static_cast<std::size_t>(rows) * sizeof(float);
                    }
                }
            }
        };
        const std::string head_name = sources.resolve("lm_head.weight", "output.weight");
        add_tensor_bytes(head_name, arch_.vocab_size, arch_.hidden);
        for (int l = 0; l < arch_.num_layers; ++l) {
            add_tensor_bytes(sources.layer(l, "self_attn.q_proj.weight", "attn_q.weight"),
                             arch_.q_dim(), arch_.hidden);
            add_tensor_bytes(sources.layer(l, "self_attn.k_proj.weight", "attn_k.weight"),
                             arch_.kv_dim(), arch_.hidden);
            add_tensor_bytes(sources.layer(l, "self_attn.v_proj.weight", "attn_v.weight"),
                             arch_.kv_dim(), arch_.hidden);
            add_tensor_bytes(
                sources.layer(l, "self_attn.gate_proj.weight", "attn_gate.weight"),
                arch_.q_dim(), arch_.hidden);
            add_tensor_bytes(
                sources.layer(l, "self_attn.o_proj.weight", "attn_output.weight"),
                arch_.hidden, arch_.q_dim());
            add_tensor_bytes(sources.layer(l, "mlp.gate_proj.weight", "ffn_gate.weight"),
                             arch_.inter_size, arch_.hidden);
            add_tensor_bytes(sources.layer(l, "mlp.up_proj.weight", "ffn_up.weight"),
                             arch_.inter_size, arch_.hidden);
            add_tensor_bytes(sources.layer(l, "mlp.down_proj.weight", "ffn_down.weight"),
                             arch_.hidden, arch_.inter_size);
        }
        return total;
    }

    void finish() {
        uploader_.drain();
        cuda::sync_setup(stream_);
        if (lora_ != nullptr) {
            lora::verify_all_applied(*lora_, lora::Apply::fold, lora_applied_, "muse_glimmer");
        }
    }

    weights::Policy build_resolved_policy(const Weights& w) const {
        weights::Policy p = cfg_.policy;
        const int n = w.arch.num_layers;
        p.wproj.assign(static_cast<std::size_t>(n),
                       seen_dense_fmt_.value_or(weights::DenseFormat::bf16));
        p.wo.assign(static_cast<std::size_t>(n),
                    seen_dense_fmt_.value_or(weights::DenseFormat::bf16));
        for (int l = 0; l < n; ++l) {
            const BlockWeights& b = w.blocks[static_cast<std::size_t>(l)];
            p.wproj[static_cast<std::size_t>(l)] =
                b.qkvg.data != nullptr ? b.qkvg.format : b.w_q.format;
            p.wo[static_cast<std::size_t>(l)] = b.o_proj.format;
        }
        p.head = w.lm_head.format;
        p.embed = w.embed.format;
        p.is_embed_host = w.embed_on_host || w.embed_uva_mapped;
        return p;
    }

  private:
    static cuda::UploadSlice make_upload_slice(const checkpoint::TensorInfo& ti, void* dst) {
        return cuda::UploadSlice{
            ti.mapped,
            ti.file_offset,
            ti.bytes,
            dst,
            ti.mapped ? nullptr : ti.data,
        };
    }

    void* ensure_stage(cuda::DeviceBuffer& buf, std::size_t bytes) {
        const std::size_t aligned = math::align_up(std::max<std::size_t>(bytes, 256), k_align);
        if (buf.bytes() < aligned) {
            if (buf) cuda::sync_setup(stream_);
            buf = cuda::DeviceBuffer(aligned);
        }
        return buf.data();
    }

    void record_format(weights::DenseFormat fmt) noexcept {
        if (!seen_dense_fmt_.has_value()) seen_dense_fmt_ = fmt;
    }

    std::vector<model::TensorUploadPart> build_upload_parts(std::span<const std::string> names,
                                                            std::span<const int> part_rows,
                                                            int cols, weights::DenseFormat fmt) {
        std::vector<model::TensorUploadPart> parts;
        parts.reserve(names.size());
        for (std::size_t i = 0; i < names.size(); ++i) {
            const checkpoint::TensorInfo& ti = bundle_.require(names[i]);
            const std::size_t expect = dense_data_bytes(fmt, part_rows[i], cols);
            SEPPIA_CHECK(ti.bytes == expect,
                         "muse_glimmer::load: byte size mismatch for " + names[i]);
            parts.push_back(model::TensorUploadPart{&ti, part_rows[i]});
        }
        return parts;
    }

    void upload_parts_raw(std::span<const std::string> names, std::span<const int> part_rows,
                          int cols, weights::DenseFormat fmt, std::byte* dst) {
        std::size_t off = 0;
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(names.size());
        for (std::size_t i = 0; i < names.size(); ++i) {
            const checkpoint::TensorInfo& ti = bundle_.require(names[i]);
            const std::size_t expect = dense_data_bytes(fmt, part_rows[i], cols);
            SEPPIA_CHECK(ti.bytes == expect,
                         "muse_glimmer::load: byte size mismatch for " + names[i]);
            slices.push_back(make_upload_slice(ti, dst + off));
            off += expect;
        }
        uploader_.upload(slices, stream_);
    }

    void upload_parts_as_bf16(std::span<const std::string> names, std::span<const int> part_rows,
                              int cols, void* dst_dev) {
        std::size_t off = 0;
        std::vector<cuda::UploadSlice> bf16_slices;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const checkpoint::TensorInfo& ti = bundle_.require(names[i]);
            const std::size_t elems =
                static_cast<std::size_t>(part_rows[i]) * static_cast<std::size_t>(cols);
            const std::size_t bytes = elems * sizeof(uint16_t);
            if (ti.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(ti.bytes == bytes,
                             "muse_glimmer::load: bf16 size mismatch for " + names[i]);
                bf16_slices.push_back(
                    make_upload_slice(ti, static_cast<std::byte*>(dst_dev) + off));
            } else {
                const std::vector<float> vals = model::read_tensor_f32(bundle_, ti);
                SEPPIA_CHECK(vals.size() == elems,
                             "muse_glimmer::load: float numel mismatch for " + names[i]);
                std::vector<uint16_t> h_bf16(elems);
                for (std::size_t j = 0; j < elems; ++j) h_bf16[j] = f32_to_bf16(vals[j]);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dst_dev) + off, h_bf16.data(),
                                           bytes, cudaMemcpyHostToDevice, stream_));
                cuda::sync_setup(stream_);
            }
            off += bytes;
        }
        if (!bf16_slices.empty()) {
            uploader_.upload(bf16_slices, stream_);
        }
    }

    void fold_lora_bf16(std::string_view key, void* dst_bf16, int rows, int cols) {
        const std::size_t fac_bytes = lora::factor_bytes(*lora_, lora::Apply::fold, key);
        void* fac_ptr = ensure_stage(lora_factor_stage_, std::max<std::size_t>(fac_bytes, 256));
        const std::vector<lora::Factors> factors =
            lora::read_factors(*lora_, lora::Apply::fold, key, fac_ptr, stream_, &uploader_);
        if (!lora_fold_scratch_) {
            lora_fold_scratch_ = cuda::DeviceBuffer(k_lora_fold_scratch_bytes);
        }
        lora::fold_bf16(dst_bf16, rows, cols, factors, stream_, lora_fold_scratch_.data(),
                        lora_fold_scratch_.bytes());
        cuda::sync_setup(stream_);
        lora_applied_.emplace(key);
    }

    weights::Dense load_lora_folded_quant(std::span<const std::string> names,
                                          std::span<const int> part_rows, int total_rows, int cols,
                                          weights::DenseFormat fmt, std::string_view lora_key) {
        const std::size_t bf16_b =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) *
            sizeof(uint16_t);
        void* dst = heap_.alloc(bf16_b, k_align);
        if (fmt == weights::DenseFormat::q8_0) {
            const std::size_t elems =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
            const std::size_t n_blk = elems / 32u;
            const std::vector<model::TensorUploadPart> parts =
                build_upload_parts(names, part_rows, cols, fmt);
            cuda::DeviceBuffer split_buf(elems + n_blk * sizeof(uint16_t));
            auto* sp = static_cast<std::byte*>(split_buf.data());
            model::upload_split_q8_0_chunked(parts, total_rows, cols, sp, sp + elems, uploader_,
                                             stream_);
            weights::Dense src{sp, sp + elems, nullptr, nullptr, total_rows, cols, 0,
                               weights::DenseFormat::q8_0};
            kernels::dense::dequant_rows(src, dst, stream_);
            cuda::sync_setup(stream_);
        } else {
            const std::size_t raw_b = dense_data_bytes(fmt, total_rows, cols);
            auto* raw_stage = static_cast<std::byte*>(ensure_stage(raw_stage_, raw_b));
            upload_parts_raw(names, part_rows, cols, fmt, raw_stage);
            weights::Dense src{raw_stage, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
            kernels::dense::dequant_rows(src, dst, stream_);
            cuda::sync_setup(stream_);
        }
        fold_lora_bf16(lora_key, dst, total_rows, cols);
        weights::Dense out{};
        out.data = dst;
        out.rows = total_rows;
        out.cols = cols;
        out.format = weights::DenseFormat::bf16;
        record_format(weights::DenseFormat::bf16);
        return out;
    }

    const checkpoint::Bundle& bundle_;
    const ArchParams& arch_;
    const RuntimeConfig& cfg_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    bool allow_s8tc_ = false;
    bool preswizzle_nvfp4_scales_ = false;
    cuda::Uploader uploader_;
    cuda::DeviceBuffer raw_stage_;
    cuda::DeviceBuffer lora_factor_stage_;
    cuda::DeviceBuffer lora_fold_scratch_;
    std::unique_ptr<lora::Stack> lora_;
    std::unordered_set<std::string> lora_applied_;
    std::optional<weights::DenseFormat> seen_dense_fmt_;
};

}  // namespace

std::unique_ptr<Weights> Runtime::load_weights_impl() {
    auto w = std::make_unique<Weights>();
    w->arch = load_arch_params(cfg_.model_path);
    w->arch.validate();

    const checkpoint::Bundle bundle(cfg_.model_path, cfg_.extra_weights);
    if (bundle.container() == weights::Container::gguf) {
        w->arch.has_centered_layer_norms = false;
        w->arch.rope_kind = RopeKind::interleaved;
    }

    w->heap = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
    Loader ld(bundle, w->arch, cfg_, w->heap, stream_.get());
    w->has_vision = ld.sources.has_vision || w->arch.has_vision;

    const std::size_t non_embed_est = ld.estimate_non_embed_vram_bytes();
    const std::size_t reserve_bytes =
        math::align_up(non_embed_est + (std::size_t{4} << 30), std::size_t{256} << 20);
    if (!w->heap.is_fallback()) {
        w->heap.reserve(reserve_bytes);
    }

    const bool all_fuse_qkvg = ld.sources.fuse_qkvg;
    const bool all_fuse_gate_up = ld.sources.fuse_gate_up;
    ld.init_lora();

    const weights::DenseFormat base_float_fmt =
        (!cfg_.policy.wproj.empty() &&
         (cfg_.policy.wproj[0] == weights::DenseFormat::fp8 ||
          cfg_.policy.wproj[0] == weights::DenseFormat::int8))
            ? cfg_.policy.wproj[0]
            : weights::DenseFormat::bf16;
    const std::optional<weights::DenseFormat> float_target = base_float_fmt;

    ld.load_embedding(*w, non_embed_est);

    if (cfg_.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm()) {
        const std::size_t gu_swz = all_fuse_gate_up
                                       ? kernels::dense::nvfp4_swizzled_scale_bytes(
                                             2 * w->arch.inter_size, w->arch.hidden)
                                       : (2u * kernels::dense::nvfp4_swizzled_scale_bytes(
                                                   w->arch.inter_size, w->arch.hidden));
        const std::size_t dn_swz =
            kernels::dense::nvfp4_swizzled_scale_bytes(w->arch.hidden, w->arch.inter_size);
        const std::size_t total_swz_bytes =
            static_cast<std::size_t>(w->arch.num_layers) * (gu_swz + dn_swz);
        constexpr std::size_t k_swz_vram_headroom_bytes = std::size_t{3} << 30;
        if (const auto vram_info = cuda::try_device_vram_info();
            vram_info &&
            vram_info->free_bytes >= non_embed_est + total_swz_bytes + k_swz_vram_headroom_bytes) {
            ld.set_preswizzle_nvfp4_scales(true);
        }
    }

    w->blocks.resize(static_cast<std::size_t>(w->arch.num_layers));
    int swa_idx = 0;
    int full_idx = 0;
    bool noted_qkvg_split = false;
    bool noted_mlp_split = false;

    const bool shift_layer_norms = w->arch.has_centered_layer_norms;
    for (int l = 0; l < w->arch.num_layers; ++l) {
        BlockWeights& blk = w->blocks[static_cast<std::size_t>(l)];
        blk.is_sliding = w->arch.layer_is_sliding(l);
        blk.rope_theta = w->arch.rope_theta_for(l);
        if (blk.is_sliding) {
            blk.swa_idx = swa_idx++;
        } else {
            blk.full_idx = full_idx++;
        }

        blk.attn_norm = ld.load_norm_f32(
            ld.sources.layer(l, "input_layernorm.weight", "attn_norm.weight"),
            w->arch.hidden, shift_layer_norms);
        blk.post_attn_norm = ld.load_norm_f32(
            ld.sources.layer(l, "post_attention_layernorm.weight",
                                    "post_attention_norm.weight"),
            w->arch.hidden, shift_layer_norms);
        blk.ffn_norm = ld.load_norm_f32(
            ld.sources.layer(l, "pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            w->arch.hidden, shift_layer_norms);
        blk.post_ffn_norm = ld.load_norm_f32(
            ld.sources.layer(l, "post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
            w->arch.hidden, shift_layer_norms);

        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::array<std::string, 4> qkvg_names{
            ld.sources.layer(l, "self_attn.q_proj.weight", "attn_q.weight"),
            ld.sources.layer(l, "self_attn.k_proj.weight", "attn_k.weight"),
            ld.sources.layer(l, "self_attn.v_proj.weight", "attn_v.weight"),
            ld.sources.layer(l, "self_attn.gate_proj.weight", "attn_gate.weight"),
        };
        if (all_fuse_qkvg && ld.can_fuse_parts(qkvg_names, false)) {
            const std::array<int, 4> part_rows{w->arch.q_dim(), w->arch.kv_dim(), w->arch.kv_dim(),
                                               w->arch.q_dim()};
            blk.qkvg = ld.load_dense_stacked(qkvg_names, part_rows, w->arch.hidden, lp + "qkvg",
                                             weights::Nvfp4ActMode::a16_only, true, float_target);
        } else {
            if (!noted_qkvg_split) {
                perf::state().note("qkvg_split_fallback",
                                   "muse_glimmer: Q/K/V/Gate loaded as split projections");
                noted_qkvg_split = true;
            }
            const std::array<int, 1> q_r{w->arch.q_dim()};
            const std::array<int, 1> kv_r{w->arch.kv_dim()};
            blk.w_q = ld.load_dense_stacked(std::span<const std::string>(&qkvg_names[0], 1), q_r,
                                            w->arch.hidden, lp + "q_proj",
                                            weights::Nvfp4ActMode::a16_only, true, float_target);
            blk.w_k = ld.load_dense_stacked(std::span<const std::string>(&qkvg_names[1], 1), kv_r,
                                            w->arch.hidden, lp + "k_proj",
                                            weights::Nvfp4ActMode::a16_only, true, float_target);
            blk.w_v = ld.load_dense_stacked(std::span<const std::string>(&qkvg_names[2], 1), kv_r,
                                            w->arch.hidden, lp + "v_proj",
                                            weights::Nvfp4ActMode::a16_only, true, float_target);
            blk.w_gate = ld.load_dense_stacked(std::span<const std::string>(&qkvg_names[3], 1), q_r,
                                               w->arch.hidden, lp + "gate_proj",
                                               weights::Nvfp4ActMode::a16_only, true, float_target);
        }

        const std::array<std::string, 1> o_names{
            ld.sources.layer(l, "self_attn.o_proj.weight", "attn_output.weight")};
        const std::array<int, 1> o_rows{w->arch.hidden};
        blk.o_proj = ld.load_dense_stacked(o_names, o_rows, w->arch.q_dim(), lp + "o_proj",
                                           weights::Nvfp4ActMode::a16_only, true, float_target);

        const std::array<std::string, 2> gu_names{
            ld.sources.layer(l, "mlp.gate_proj.weight", "ffn_gate.weight"),
            ld.sources.layer(l, "mlp.up_proj.weight", "ffn_up.weight"),
        };
        if (all_fuse_gate_up && ld.can_fuse_parts(gu_names, true)) {
            const std::array<int, 2> gu_rows{w->arch.inter_size, w->arch.inter_size};
            const weights::Dense w_gu = ld.load_dense_stacked(
                gu_names, gu_rows, w->arch.hidden, lp + "gate_up",
                weights::Nvfp4ActMode::auto_pick, true, float_target);
            blk.mlp.fc1 = nn::Linear{w_gu, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        } else {
            if (!noted_mlp_split) {
                perf::state().note("mlp_split_fallback",
                                   "muse_glimmer: MLP gate/up loaded as split projections");
                noted_mlp_split = true;
            }
            const std::array<int, 1> inter_r{w->arch.inter_size};
            const weights::Dense w_g = ld.load_dense_stacked(
                std::span<const std::string>(&gu_names[0], 1), inter_r, w->arch.hidden,
                lp + "mlp_gate", weights::Nvfp4ActMode::auto_pick, true, float_target);
            const weights::Dense w_u = ld.load_dense_stacked(
                std::span<const std::string>(&gu_names[1], 1), inter_r, w->arch.hidden,
                lp + "mlp_up", weights::Nvfp4ActMode::auto_pick, true, float_target);
            blk.mlp.fc1 = nn::Linear{w_g, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
            blk.mlp.up = nn::Linear{w_u, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        }
        const std::array<std::string, 1> down_names{
            ld.sources.layer(l, "mlp.down_proj.weight", "ffn_down.weight")};
        const std::array<int, 1> down_rows{w->arch.hidden};
        const weights::Dense w_down = ld.load_dense_stacked(
            down_names, down_rows, w->arch.inter_size, lp + "mlp_down",
            weights::Nvfp4ActMode::auto_pick, true, float_target);
        blk.mlp.fc2 = nn::Linear{w_down, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        blk.mlp.act = nn::Activation::swiglu;
        blk.mlp.chunk_rows = 4096;
    }

    w->output_norm = ld.load_norm_f32(
        ld.sources.resolve("model.language_model.norm.weight", "output_norm.weight"), w->arch.hidden,
        k_final_norm_is_centered);

    const std::array<std::string, 1> head_names{ld.sources.resolve("lm_head.weight", "output.weight")};
    const std::array<int, 1> head_rows{w->arch.vocab_size};
    w->lm_head = ld.load_dense_stacked(head_names, head_rows, w->arch.hidden, "lm_head",
                                       weights::Nvfp4ActMode::a16_only, true,
                                       weights::DenseFormat::bf16);

    ld.finish();
    w->resolved_policy = ld.build_resolved_policy(*w);

    uint64_t h = k_fnv_offset;
    h = hash_string(h, k_family_name);
    h = hash_mix(h, static_cast<uint64_t>(w->arch.hidden));
    h = hash_mix(h, static_cast<uint64_t>(w->arch.num_layers));
    h = hash_mix(h, static_cast<uint64_t>(w->arch.vocab_size));
    h = hash_mix(h, static_cast<uint64_t>(bundle.size()));
    h = hash_mix(h, qcache::fingerprint(cfg_.model_path, cfg_.extra_weights));
    h = lora::hash_files(h, cfg_.loras);
    w->hash = h;

    return w;
}

}  // namespace seppia::models::muse_glimmer
