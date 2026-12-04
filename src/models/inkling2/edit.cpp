#include "models/inkling2/edit.h"

#include "core/host/math.h"
#include "core/host/safetensors.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::edit {
namespace {

constexpr std::size_t k_vec_align_bytes = 16;
constexpr std::size_t k_visit_count = static_cast<std::size_t>(seppia::models::inkling2::k_visits);
constexpr std::size_t k_hidden_elems = static_cast<std::size_t>(seppia::models::inkling2::k_hidden);
constexpr std::size_t k_dirs_elems = k_visit_count * k_hidden_elems;

std::vector<float> read_checked_f32(const safetensors::File& file, std::string_view name,
                                    std::size_t expected_elems, const char* kind_label) {
    const safetensors::TensorInfo& info = file.require(name);
    const weights::Storage s = info.require_storage();
    if (s != weights::Storage::f32 && s != weights::Storage::bf16) {
        throw std::runtime_error(std::string(kind_label) + ": tensor '" + std::string(name) +
                                 "' must be F32 or BF16");
    }
    if (info.numel() != expected_elems) {
        throw std::runtime_error(std::string(kind_label) + ": tensor '" + std::string(name) +
                                 "' has " + std::to_string(info.numel()) + " elements, expected " +
                                 std::to_string(expected_elems));
    }
    return file.read_f32(name);
}

void normalize_rows(std::vector<float>& dirs) {
    for (std::size_t v = 0; v < k_visit_count; ++v) {
        float* row = dirs.data() + v * k_hidden_elems;
        double sum_sq = 0.0;
        for (std::size_t c = 0; c < k_hidden_elems; ++c) {
            sum_sq += static_cast<double>(row[c]) * static_cast<double>(row[c]);
        }
        const float norm = std::max(static_cast<float>(std::sqrt(sum_sq)), 1e-12f);
        for (std::size_t c = 0; c < k_hidden_elems; ++c) row[c] /= norm;
    }
}

std::size_t append_aligned_floats(std::vector<std::byte>& blob, const float* src,
                                  std::size_t count) {
    const std::size_t offset = math::align_up(blob.size(), k_vec_align_bytes);
    const std::size_t bytes = count * sizeof(float);
    blob.resize(offset + bytes, std::byte{0});
    if (bytes > 0) std::memcpy(blob.data() + offset, src, bytes);
    return offset;
}

uint32_t canonical_f32_bits(float v) noexcept {
    return v == 0.0f ? 0u : std::bit_cast<uint32_t>(v);
}

uint64_t hash_parsed(const ParsedPlan& plan) noexcept {
    if (plan.kind == Kind::none) return 0;
    uint64_t h = math::k_fnv1a64_offset;
    auto feed_u8 = [&](uint8_t b) {
        h ^= static_cast<uint64_t>(b);
        h *= math::k_fnv1a64_prime;
    };
    auto feed_u32 = [&](uint32_t v) {
        h = math::fnv1a64(&v, sizeof(v), h);
    };
    auto feed_slice = [&](std::size_t off, std::size_t floats) {
        if (off == k_no_offset) {
            feed_u8(0);
            return;
        }
        feed_u8(1);
        const auto* ptr = reinterpret_cast<const float*>(plan.blob.data() + off);
        for (std::size_t i = 0; i < floats; ++i) feed_u32(canonical_f32_bits(ptr[i]));
    };

    feed_u8(static_cast<uint8_t>(plan.kind));
    for (const auto* arr : {&plan.attn, &plan.mlp}) {
        for (const VisitOffsets& vo : *arr) {
            feed_u8(static_cast<uint8_t>(vo.ablation));
            feed_u32(canonical_f32_bits(vo.steer_alpha));
            feed_slice(vo.ablation_params_off, 4);
            feed_slice(vo.ablation_dir_off, k_hidden_elems);
            feed_slice(vo.ablation_detector_off, k_hidden_elems);
            feed_slice(vo.steer_vec_off, k_hidden_elems);
        }
    }
    return math::splitmix64(h);
}

void load_ablation_into(const std::filesystem::path& path, ParsedPlan& plan) {
    const safetensors::File file(path);
    const bool is_plain = file.contains("attn_w");
    const bool has_det = !is_plain && (file.contains("attn_det") || file.contains("mlp_det"));
    const float floor_val =
        (!is_plain && read_checked_f32(file, "gate", 1, "ablation")[0] != 0.0f)
            ? 0.0f
            : -std::numeric_limits<float>::max();

    auto load_branch = [&](const std::string& prefix,
                           std::array<VisitOffsets, seppia::models::inkling2::k_visits>& target) {
        std::vector<float> dirs =
            read_checked_f32(file, prefix + "_dirs", k_dirs_elems, "ablation");
        normalize_rows(dirs);

        const std::vector<float> weights = read_checked_f32(
            file, prefix + (is_plain ? "_w" : "_weight"), k_visit_count, "ablation");
        const std::vector<float> offsets =
            is_plain ? std::vector<float>(k_visit_count, 0.0f)
                     : read_checked_f32(file, prefix + "_offset", k_visit_count, "ablation");

        std::vector<float> det;
        std::vector<float> thresholds(k_visit_count, 0.0f);
        if (has_det) {
            det = read_checked_f32(file, prefix + "_det", k_dirs_elems, "ablation");
            thresholds = read_checked_f32(file, prefix + "_threshold", k_visit_count, "ablation");
        }

        const AblationKind active_kind =
            is_plain ? AblationKind::plain
                     : (has_det ? AblationKind::detected : AblationKind::gated);

        for (std::size_t v = 0; v < k_visit_count; ++v) {
            if (!std::isfinite(weights[v]) || !std::isfinite(offsets[v]) ||
                !std::isfinite(thresholds[v])) {
                throw std::runtime_error("ablation: non-finite parameter at visit " +
                                         std::to_string(v));
            }
            if (weights[v] == 0.0f) continue;

            VisitOffsets& vo = target[v];
            vo.ablation = active_kind;
            const std::array<float, 4> params = {weights[v], offsets[v], floor_val, thresholds[v]};
            vo.ablation_params_off = append_aligned_floats(plan.blob, params.data(), params.size());
            vo.ablation_dir_off =
                append_aligned_floats(plan.blob, dirs.data() + v * k_hidden_elems, k_hidden_elems);
            if (has_det) {
                vo.ablation_detector_off = append_aligned_floats(
                    plan.blob, det.data() + v * k_hidden_elems, k_hidden_elems);
            }
        }
    };

    load_branch("attn", plan.attn);
    load_branch("mlp", plan.mlp);
}

void load_steer_into(const std::filesystem::path& path, float steer_scale, ParsedPlan& plan) {
    if (!std::isfinite(steer_scale)) {
        throw std::invalid_argument("steer: steer_scale must be finite");
    }
    const safetensors::File file(path);
    const bool has_attn_vecs = file.contains("attn_vecs");
    const bool has_attn_alpha = file.contains("attn_alpha");
    const bool has_mlp_vecs = file.contains("mlp_vecs");
    const bool has_mlp_alpha = file.contains("mlp_alpha");

    if (has_attn_vecs != has_attn_alpha) {
        throw std::runtime_error("steer: attn_vecs and attn_alpha must both be present");
    }
    if (has_mlp_vecs != has_mlp_alpha) {
        throw std::runtime_error("steer: mlp_vecs and mlp_alpha must both be present");
    }
    if (!has_attn_vecs && !has_mlp_vecs) {
        throw std::runtime_error("steer: file must contain attn_vecs/attn_alpha or mlp_vecs/mlp_alpha");
    }

    auto load_branch = [&](const std::string& prefix,
                           std::array<VisitOffsets, seppia::models::inkling2::k_visits>& target) {
        const std::vector<float> vecs =
            read_checked_f32(file, prefix + "_vecs", k_dirs_elems, "steer");
        const std::vector<float> alphas =
            read_checked_f32(file, prefix + "_alpha", k_visit_count, "steer");

        for (std::size_t v = 0; v < k_visit_count; ++v) {
            if (!std::isfinite(alphas[v])) {
                throw std::runtime_error("steer: non-finite alpha at visit " + std::to_string(v));
            }
            const float effective_alpha = alphas[v] * steer_scale;
            if (effective_alpha == 0.0f) continue;

            VisitOffsets& vo = target[v];
            vo.steer_alpha = effective_alpha;
            vo.steer_vec_off =
                append_aligned_floats(plan.blob, vecs.data() + v * k_hidden_elems, k_hidden_elems);
        }
    };

    if (has_attn_vecs) load_branch("attn", plan.attn);
    if (has_mlp_vecs) load_branch("mlp", plan.mlp);
}

}  // namespace

ParsedPlan parse(const Settings& settings) {
    ParsedPlan plan{};
    if (settings.ablation_path && !settings.ablation_path->empty()) {
        load_ablation_into(*settings.ablation_path, plan);
    }
    if (settings.steer_path && !settings.steer_path->empty()) {
        load_steer_into(*settings.steer_path, settings.steer_scale, plan);
    }

    bool any_ablation = false;
    bool any_steer = false;
    for (const auto* arr : {&plan.attn, &plan.mlp}) {
        for (const VisitOffsets& vo : *arr) {
            if (vo.has_ablation()) any_ablation = true;
            if (vo.has_steer()) any_steer = true;
        }
    }

    if (any_ablation && any_steer) {
        plan.kind = Kind::combined;
    } else if (any_ablation) {
        plan.kind = Kind::ablation;
    } else if (any_steer) {
        plan.kind = Kind::steer;
    } else {
        plan.kind = Kind::none;
        plan.blob.clear();
    }

    plan.hash = hash_parsed(plan);
    return plan;
}

}  // namespace seppia::edit
