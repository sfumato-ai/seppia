#include "weights/edit.h"

#include "core/checked.h"
#include "weights/io/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "weights/io/safetensors.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::weights {
namespace {

constexpr std::size_t k_vec_align_bytes = 16;

bool is_gguf_path(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".gguf";
}

std::vector<float> read_checked_f32(const safetensors::File& file, std::string_view name,
                                    std::size_t expected_elems, const char* kind_label) {
    const safetensors::TensorInfo& info = file.require(name);
    const Storage s = info.require_storage();
    if (s != Storage::f32 && s != Storage::bf16) {
        throw std::runtime_error(std::string(kind_label) + ": tensor '" + std::string(name) +
                                 "' must be F32 or BF16");
    }
    if (info.numel() != expected_elems) {
        throw std::runtime_error(std::string(kind_label) + ": tensor '" + std::string(name) +
                                 "' has " + std::to_string(info.numel()) + " elements, expected " +
                                 std::to_string(expected_elems));
    }
    std::vector<float> vals = file.read_f32(name);
    for (float v : vals) {
        if (!std::isfinite(v)) {
            throw std::runtime_error(std::string(kind_label) + ": non-finite value in tensor '" +
                                     std::string(name) + "'");
        }
    }
    return vals;
}

void normalize_rows(std::vector<float>& dirs, std::size_t visit_count, std::size_t hidden_elems) {
    for (std::size_t v = 0; v < visit_count; ++v) {
        float* row = dirs.data() + v * hidden_elems;
        double sum_sq = 0.0;
        for (std::size_t c = 0; c < hidden_elems; ++c) {
            sum_sq += static_cast<double>(row[c]) * static_cast<double>(row[c]);
        }
        const float norm = std::max(static_cast<float>(std::sqrt(sum_sq)), 1e-12f);
        for (std::size_t c = 0; c < hidden_elems; ++c) row[c] /= norm;
    }
}

std::size_t append_aligned_floats(std::vector<std::byte>& blob, const float* src,
                                  std::size_t count) {
    const std::size_t offset = checked::align_up(blob.size(), k_vec_align_bytes);
    const std::size_t bytes = checked::mul(count, sizeof(float));
    blob.resize(checked::add(offset, bytes), std::byte{0});
    if (bytes > 0) std::memcpy(blob.data() + offset, src, bytes);
    return offset;
}

uint32_t canonical_f32_bits(float v) noexcept {
    return v == 0.0f ? 0u : std::bit_cast<uint32_t>(v);
}

uint64_t hash_parsed(const ParsedEditPlan& plan) noexcept {
    if (plan.kind == edit::Kind::none) return 0;
    const std::size_t hidden_elems = static_cast<std::size_t>(plan.hidden);
    uint64_t h = math::k_fnv1a64_offset;
    auto feed_u8 = [&](uint8_t b) {
        h ^= static_cast<uint64_t>(b);
        h *= math::k_fnv1a64_prime;
    };
    auto feed_u32 = [&](uint32_t v) {
        h = math::fnv1a64(&v, sizeof(v), h);
    };
    auto feed_slice = [&](std::size_t off, std::size_t floats) {
        if (off == k_no_edit_offset) {
            feed_u8(0);
            return;
        }
        feed_u8(1);
        const auto* ptr = reinterpret_cast<const float*>(plan.blob.data() + off);
        for (std::size_t i = 0; i < floats; ++i) feed_u32(canonical_f32_bits(ptr[i]));
    };

    feed_u8(static_cast<uint8_t>(plan.kind));
    feed_u32(static_cast<uint32_t>(plan.hidden));
    feed_u32(static_cast<uint32_t>(plan.attn.size()));
    feed_u32(static_cast<uint32_t>(plan.mlp.size()));
    for (const auto* arr : {&plan.attn, &plan.mlp}) {
        for (const EditVisitOffsets& vo : *arr) {
            feed_u8(static_cast<uint8_t>(vo.ablation));
            feed_u32(canonical_f32_bits(vo.steer_alpha));
            feed_slice(vo.ablation_params_off, 4);
            feed_slice(vo.ablation_dir_off, hidden_elems);
            feed_slice(vo.ablation_detector_off, hidden_elems);
            feed_slice(vo.steer_vec_off, hidden_elems);
        }
    }
    const uint64_t out = math::splitmix64(h);
    return out == 0 ? 1 : out;
}

void load_ablation_into(const std::filesystem::path& path, const ModelConfig& cfg,
                        ParsedEditPlan& plan) {
    const std::size_t visit_count = static_cast<std::size_t>(cfg.effective_visits());
    const std::size_t hidden_elems = static_cast<std::size_t>(cfg.hidden);
    const std::size_t dirs_elems = checked::mul(visit_count, hidden_elems);

    const safetensors::File file(path);
    const bool is_plain = file.contains("attn_w");
    const bool has_det = !is_plain && (file.contains("attn_det") || file.contains("mlp_det"));
    const float floor_val =
        (!is_plain && read_checked_f32(file, "gate", 1, "ablation")[0] != 0.0f)
            ? 0.0f
            : -std::numeric_limits<float>::max();

    auto load_branch = [&](const std::string& prefix, std::vector<EditVisitOffsets>& target) {
        std::vector<float> dirs =
            read_checked_f32(file, prefix + "_dirs", dirs_elems, "ablation");
        normalize_rows(dirs, visit_count, hidden_elems);

        const std::vector<float> weights = read_checked_f32(
            file, prefix + (is_plain ? "_w" : "_weight"), visit_count, "ablation");
        const std::vector<float> offsets =
            is_plain ? std::vector<float>(visit_count, 0.0f)
                     : read_checked_f32(file, prefix + "_offset", visit_count, "ablation");

        std::vector<float> det;
        std::vector<float> thresholds(visit_count, 0.0f);
        if (has_det) {
            det = read_checked_f32(file, prefix + "_det", dirs_elems, "ablation");
            thresholds = read_checked_f32(file, prefix + "_threshold", visit_count, "ablation");
        }

        const edit::AblationKind active_kind =
            is_plain ? edit::AblationKind::plain
                     : (has_det ? edit::AblationKind::detected : edit::AblationKind::gated);

        for (std::size_t v = 0; v < visit_count; ++v) {
            if (!std::isfinite(weights[v]) || !std::isfinite(offsets[v]) ||
                !std::isfinite(thresholds[v])) {
                throw std::runtime_error("ablation: non-finite parameter at visit " +
                                         std::to_string(v));
            }
            if (weights[v] == 0.0f) continue;

            EditVisitOffsets& vo = target[v];
            vo.ablation = active_kind;
            const std::array<float, 4> params = {weights[v], offsets[v], floor_val, thresholds[v]};
            vo.ablation_params_off = append_aligned_floats(plan.blob, params.data(), params.size());
            vo.ablation_dir_off =
                append_aligned_floats(plan.blob, dirs.data() + v * hidden_elems, hidden_elems);
            if (has_det) {
                vo.ablation_detector_off = append_aligned_floats(
                    plan.blob, det.data() + v * hidden_elems, hidden_elems);
            }
        }
    };

    load_branch("attn", plan.attn);
    load_branch("mlp", plan.mlp);
}

void load_steer_into(const std::filesystem::path& path, float steer_scale, const ModelConfig& cfg,
                     ParsedEditPlan& plan) {
    if (!std::isfinite(steer_scale)) {
        throw std::invalid_argument("steer: steer_scale must be finite");
    }
    const std::size_t visit_count = static_cast<std::size_t>(cfg.effective_visits());
    const std::size_t hidden_elems = static_cast<std::size_t>(cfg.hidden);
    const std::size_t dirs_elems = checked::mul(visit_count, hidden_elems);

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

    auto load_branch = [&](const std::string& prefix, std::vector<EditVisitOffsets>& target) {
        const std::vector<float> vecs =
            read_checked_f32(file, prefix + "_vecs", dirs_elems, "steer");
        const std::vector<float> alphas =
            read_checked_f32(file, prefix + "_alpha", visit_count, "steer");

        for (std::size_t v = 0; v < visit_count; ++v) {
            if (!std::isfinite(alphas[v])) {
                throw std::runtime_error("steer: non-finite alpha at visit " + std::to_string(v));
            }
            const float effective_alpha = alphas[v] * steer_scale;
            if (!std::isfinite(effective_alpha)) {
                throw std::runtime_error("steer: alpha * steer_scale overflowed at visit " +
                                         std::to_string(v));
            }
            if (effective_alpha == 0.0f) continue;

            EditVisitOffsets& vo = target[v];
            vo.steer_alpha = effective_alpha;
            vo.steer_vec_off =
                append_aligned_floats(plan.blob, vecs.data() + v * hidden_elems, hidden_elems);
        }
    };

    if (has_attn_vecs) load_branch("attn", plan.attn);
    if (has_mlp_vecs) load_branch("mlp", plan.mlp);
}

int direction_layer(std::string_view name) {
    constexpr std::string_view k_prefix = "direction.";
    if (!name.starts_with(k_prefix)) return -1;
    const std::string_view suffix = name.substr(k_prefix.size());
    if (suffix.empty()) {
        throw std::runtime_error("control_vector: invalid tensor name '" + std::string(name) + "'");
    }
    int layer = -1;
    const char* end = suffix.data() + suffix.size();
    const auto [stop, err] = std::from_chars(suffix.data(), end, layer);
    if (err != std::errc{} || stop != end || layer < 0) {
        throw std::runtime_error("control_vector: invalid tensor name '" + std::string(name) + "'");
    }
    return layer;
}

void validate_cvec_tensor(const gguf::TensorInfo& t, int expected_hidden) {
    if (t.storage != Storage::f32 && t.storage != Storage::f16 &&
        t.storage != Storage::bf16) {
        throw std::runtime_error("control_vector: tensor '" + t.name +
                                 "' must be F32, F16, or BF16");
    }
    const std::span<const int64_t> ne = weights::squeeze_trailing_ones(t.ne, 1);
    if (ne.size() != 1 || ne[0] != static_cast<int64_t>(expected_hidden)) {
        throw std::runtime_error("control_vector: tensor '" + t.name + "' must be 1D [" +
                                 std::to_string(expected_hidden) + "]");
    }
}

void load_control_vectors_into(std::span<const edit::ControlVector> cvecs, int layer_start,
                               int layer_end, const ModelConfig& cfg, ParsedEditPlan& plan) {
    if (layer_start > 0 && layer_end > 0 && layer_start > layer_end) {
        throw std::invalid_argument("control_vector: layer_start must be <= layer_end");
    }
    const int n_layers = cfg.num_layers;
    if (n_layers <= 0 || cfg.hidden <= 0 || cfg.effective_visits() < n_layers) {
        throw std::invalid_argument("control_vector: invalid ModelConfig dimensions");
    }

    const int lo = layer_start <= 0 ? 1 : layer_start;
    const int hi = layer_end <= 0 ? (n_layers - 1) : std::min(layer_end, n_layers - 1);
    const std::size_t hidden_elems = static_cast<std::size_t>(cfg.hidden);

    std::vector<std::vector<double>> accum(static_cast<std::size_t>(n_layers));

    for (const edit::ControlVector& cv : cvecs) {
        if (cv.path.empty()) {
            throw std::invalid_argument("control_vector: empty path");
        }
        if (!std::isfinite(cv.scale)) {
            throw std::invalid_argument("control_vector: scale must be finite");
        }
        const gguf::File file(cv.path);
        bool saw_direction = false;
        bool saw_valid_layer = false;
        for (const gguf::TensorInfo& t : file.tensors()) {
            const int k = direction_layer(t.name);
            if (k < 0) continue;
            if (k > n_layers) {
                throw std::runtime_error("control_vector: layer " + std::to_string(k) +
                                         " out of range [0, " + std::to_string(n_layers - 1) +
                                         "]");
            }
            saw_direction = true;
            if (k < n_layers) saw_valid_layer = true;
            validate_cvec_tensor(t, cfg.hidden);
            if (k < lo || k > hi || cv.scale == 0.0f) continue;

            const std::vector<float> vals = file.read_f32(t.name);
            std::vector<double>& dst = accum[static_cast<std::size_t>(k)];
            if (dst.empty()) dst.assign(hidden_elems, 0.0);
            const double sc = static_cast<double>(cv.scale);
            for (std::size_t d = 0; d < hidden_elems; ++d) {
                if (!std::isfinite(vals[d])) {
                    throw std::runtime_error("control_vector: non-finite value in '" + t.name +
                                             "'");
                }
                dst[d] += sc * static_cast<double>(vals[d]);
            }
        }
        if (!saw_direction || !saw_valid_layer) {
            throw std::runtime_error("control_vector: '" + os::path_utf8(cv.path) +
                                     "' contains no valid in-range direction.<k> tensors");
        }
    }

    std::vector<float> scaled(hidden_elems);
    for (int il = 1; il < n_layers; ++il) {
        std::vector<double>& acc = accum[static_cast<std::size_t>(il)];
        if (acc.empty()) continue;

        EditVisitOffsets& vo = plan.mlp[static_cast<std::size_t>(il)];
        if (vo.has_steer()) {
            const auto* prev = reinterpret_cast<const float*>(plan.blob.data() + vo.steer_vec_off);
            const double prev_alpha = static_cast<double>(vo.steer_alpha);
            for (std::size_t d = 0; d < hidden_elems; ++d) {
                acc[d] += prev_alpha * static_cast<double>(prev[d]);
            }
        }

        bool any_nonzero = false;
        for (std::size_t d = 0; d < hidden_elems; ++d) {
            const float v = static_cast<float>(acc[d]);
            if (!std::isfinite(v)) {
                throw std::runtime_error("control_vector: summed vector overflowed at layer " +
                                         std::to_string(il));
            }
            scaled[d] = v;
            if (v != 0.0f) any_nonzero = true;
        }
        if (!any_nonzero) {
            vo.steer_vec_off = k_no_edit_offset;
            vo.steer_alpha = 0.0f;
            continue;
        }
        vo.steer_vec_off = append_aligned_floats(plan.blob, scaled.data(), hidden_elems);
        vo.steer_alpha = 1.0f;
    }
}

}

ParsedEditPlan parse_edit(const edit::Settings& settings, const ModelConfig& cfg) {
    const bool has_ablation = settings.ablation_path && !settings.ablation_path->empty();
    const bool has_steer_path = settings.steer_path && !settings.steer_path->empty();
    const bool steer_is_gguf = has_steer_path && is_gguf_path(*settings.steer_path);

    std::vector<edit::ControlVector> cvecs = settings.control_vectors;
    if (steer_is_gguf) {
        cvecs.push_back(edit::ControlVector{*settings.steer_path, settings.steer_scale});
    }

    ParsedEditPlan plan{};
    if (!has_ablation && !has_steer_path && cvecs.empty()) {
        return plan;
    }

    const int visits = cfg.effective_visits();
    if (visits <= 0 || cfg.hidden <= 0) {
        throw std::invalid_argument("edit::parse: invalid ModelConfig dimensions");
    }
    plan.hidden = cfg.hidden;
    plan.attn.resize(static_cast<std::size_t>(visits));
    plan.mlp.resize(static_cast<std::size_t>(visits));

    if (has_ablation) {
        load_ablation_into(*settings.ablation_path, cfg, plan);
    }
    if (has_steer_path && !steer_is_gguf) {
        load_steer_into(*settings.steer_path, settings.steer_scale, cfg, plan);
    }
    if (!cvecs.empty()) {
        load_control_vectors_into(cvecs, settings.control_layer_start, settings.control_layer_end,
                                  cfg, plan);
    }

    bool any_ablation = false;
    bool any_steer = false;
    for (const auto* arr : {&plan.attn, &plan.mlp}) {
        for (const EditVisitOffsets& vo : *arr) {
            if (vo.has_ablation()) any_ablation = true;
            if (vo.has_steer()) any_steer = true;
        }
    }

    if (any_ablation && any_steer) {
        plan.kind = edit::Kind::combined;
    } else if (any_ablation) {
        plan.kind = edit::Kind::ablation;
    } else if (any_steer) {
        plan.kind = edit::Kind::steer;
    } else {
        plan.kind = edit::Kind::none;
        plan.blob.clear();
    }

    plan.hash = hash_parsed(plan);
    return plan;
}

}
