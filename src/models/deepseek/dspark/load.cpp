#include "models/deepseek/dspark.h"
#include "models/deepseek/internal.h"

#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/json.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "weights/bundle.h"
#include "models/deepseek/engram.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {

DSparkWeights::DSparkWeights() = default;
DSparkWeights::~DSparkWeights() noexcept = default;
DSparkWeights::DSparkWeights(DSparkWeights&&) noexcept = default;
DSparkWeights& DSparkWeights::operator=(DSparkWeights&&) noexcept = default;

namespace {
std::size_t dspark_scratch_bytes(const DSparkWeights& w) noexcept {
    const std::size_t h = static_cast<std::size_t>(w.hidden);
    const std::size_t blk = static_cast<std::size_t>(k_dspark_block_size);
    const std::size_t base =
        blk * h * 32u * sizeof(__nv_bfloat16) +
        blk * static_cast<std::size_t>(w.q_heads) * static_cast<std::size_t>(w.head_dim) * 8u +
        static_cast<std::size_t>(k_dspark_block_size) * static_cast<std::size_t>(w.experts) *
            sizeof(float) +
        seppia::kernels::blas::k_default_workspace_bytes + (std::size_t{16} << 20);
    return base;
}

uint64_t fnv1a_bytes(const void* data, std::size_t n, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::byte> read_tensor_host(const weights::checkpoint::Bundle& bundle,
                                        const weights::checkpoint::TensorInfo& entry) {
    return bundle.read_bytes(entry.name);
}

void* upload_raw(std::vector<cuda::DeviceBuffer>& bufs, const void* src, std::size_t bytes,
                 Stream stream) {
    cuda::DeviceBuffer buf(bytes);
    if (bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyHostToDevice, stream));
    }
    void* ptr = buf.data();
    bufs.push_back(std::move(buf));
    return ptr;
}

const float* upload_f32_tensor(const weights::checkpoint::Bundle& bundle, const std::string& name,
                               std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const weights::checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return nullptr;
    const auto f32 = weights::read_tensor_f32(bundle, *e);
    return static_cast<const float*>(
        upload_raw(bufs, f32.data(), f32.size() * sizeof(float), stream));
}

weights::Dense upload_dense_bf16(const weights::checkpoint::Bundle& bundle, const std::string& name,
                                 std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const weights::checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return {};
    weights::Dense d{};
    const std::span<const int64_t> shape = weights::effective_tensor_shape(*e, 2);
    const bool is_gguf = (e->source_container == weights::Container::gguf);
    d.rows = shape.size() >= 2 ? static_cast<int>(is_gguf ? shape[1] : shape[0])
                               : (shape.size() == 1 ? static_cast<int>(shape[0]) : 1);
    d.cols = shape.size() >= 2 ? static_cast<int>(is_gguf ? shape[0] : shape[1]) : 1;
    d.format = weights::QuantFormat::bf16;
    if (e->storage == weights::Storage::bf16) {
        auto raw = read_tensor_host(bundle, *e);
        d.data = upload_raw(bufs, raw.data(), raw.size(), stream);
    } else {
        const std::vector<float> vals = weights::read_tensor_f32(bundle, *e);
        std::vector<uint16_t> bf(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
        d.data = upload_raw(bufs, bf.data(), bf.size() * sizeof(uint16_t), stream);
    }
    return d;
}

weights::Dense upload_dense(const weights::checkpoint::Bundle& bundle, const std::string& name,
                            std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const weights::checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return {};
    const auto qfmt = weights::storage_to_quant_format(e->storage);
    if (qfmt.has_value() && !weights::is_float_storage(e->storage)) {
        weights::Dense d{};
        const std::span<const int64_t> shape = weights::effective_tensor_shape(*e, 2);
        const bool is_gguf = (e->source_container == weights::Container::gguf);
        d.rows = shape.size() >= 2 ? static_cast<int>(is_gguf ? shape[1] : shape[0])
                                   : (shape.size() == 1 ? static_cast<int>(shape[0]) : 1);
        d.cols = shape.size() >= 2 ? static_cast<int>(is_gguf ? shape[0] : shape[1]) : 1;
        d.format = *qfmt;
        auto raw = read_tensor_host(bundle, *e);
        d.data = upload_raw(bufs, raw.data(), raw.size(), stream);
        return d;
    }
    return upload_dense_bf16(bundle, name, bufs, stream);
}

void* upload_pruned_rows_raw(const std::byte* src, std::size_t row_bytes,
                             std::span<const int32_t> active_ids,
                             std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    std::vector<std::byte> packed(active_ids.size() * row_bytes);
    for (std::size_t i = 0; i < active_ids.size(); ++i) {
        std::memcpy(packed.data() + i * row_bytes,
                    src + static_cast<std::size_t>(active_ids[i]) * row_bytes, row_bytes);
    }
    return upload_raw(bufs, packed.data(), packed.size(), stream);
}

}  // namespace

std::vector<int32_t> load_expert_profile(const std::filesystem::path& path, int max_experts,
                                         int max_active, uint64_t& out_hash) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::invalid_argument("deepseek::load_expert_profile: cannot open " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    out_hash = fnv1a_bytes(text.data(), text.size());

    std::vector<int32_t> ids;
    const auto trimmed_pos = text.find_first_not_of(" \t\r\n");
    if (trimmed_pos != std::string::npos && (text[trimmed_pos] == '[' || text[trimmed_pos] == '{')) {
        auto j = parse::json_checked<nlohmann::json>(text);
        const auto& arr = j.is_object() && j.contains("experts") ? j.at("experts") : j;
        if (!arr.is_array()) {
            throw std::invalid_argument("deepseek::load_expert_profile: expected JSON array");
        }
        for (const auto& item : arr) {
            if (!item.is_number_integer()) {
                throw std::invalid_argument("deepseek::load_expert_profile: non-integer expert id");
            }
            ids.push_back(item.get<int32_t>());
        }
    } else {
        std::string cleaned = text;
        std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
        std::istringstream is(cleaned);
        int32_t id = 0;
        while (is >> id) ids.push_back(id);
    }

    std::set<int32_t> seen;
    for (int32_t id : ids) {
        if (id < 0 || id >= max_experts) {
            throw std::invalid_argument("deepseek::load_expert_profile: expert id out of range");
        }
        if (!seen.insert(id).second) {
            throw std::invalid_argument("deepseek::load_expert_profile: duplicate expert id");
        }
    }
    if (max_active > 0) {
        if (static_cast<int>(ids.size()) < max_active) {
            throw std::invalid_argument(
                "deepseek::load_expert_profile: profile has fewer experts than max_active");
        }
        ids.resize(static_cast<std::size_t>(max_active));
    }
    if (ids.empty()) {
        throw std::invalid_argument("deepseek::load_expert_profile: empty profile");
    }
    return ids;
}

std::unique_ptr<DSparkWeights> load_dspark_weights(const std::filesystem::path& weights_path,
                                                   const ModelConfig& cfg,
                                                   const spec::Settings& settings,
                                                   const gpu::Facts& /*facts*/, Stream stream) {
    weights::checkpoint::Bundle bundle(weights_path);
    SEPPIA_CHECK(bundle.find("mtp.main_proj.weight") != nullptr &&
                     bundle.find("mtp.0.hc_attn.fn.weight") != nullptr,
                 "deepseek::load_dspark_weights: checkpoint has no DSpark/MTP weights");
    auto out = std::make_unique<DSparkWeights>();
    out->num_layers =
        cfg.num_nextn_predict_layers > 0 ? cfg.num_nextn_predict_layers : k_mtp_layers;
    out->target_num_layers = cfg.num_layers > 0 ? cfg.num_layers : k_num_layers;
    out->hidden = cfg.hidden > 0 ? cfg.hidden : k_hidden_dim;
    out->vocab = cfg.vocab_size > 0 ? cfg.vocab_size : k_vocab_size;
    out->moe_inter = cfg.inter_size > 0 ? cfg.inter_size : k_moe_inter_dim;
    out->experts = k_mtp_experts;
    out->top_k = k_mtp_top_k;
    out->head_dim = cfg.head_dim > 0 ? cfg.head_dim : k_head_dim;
    out->q_heads = cfg.q_heads > 0 ? cfg.q_heads : k_q_heads;
    out->q_lora_rank = cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank;
    out->o_lora_rank = cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank;
    out->o_groups = cfg.o_groups > 0 ? cfg.o_groups : k_o_groups;
    out->hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    out->noise_token_id =
        (k_dspark_noise_token_id < out->vocab) ? k_dspark_noise_token_id : (out->vocab - 1);
    out->rms_eps = cfg.rms_norm_eps > 0.0f ? cfg.rms_norm_eps : k_rms_norm_eps;
    out->swiglu_limit = cfg.swiglu_limit > 0.0f ? cfg.swiglu_limit : k_swiglu_limit;
    out->routed_scaling_factor =
        cfg.routed_scaling_factor > 0.0f ? cfg.routed_scaling_factor : k_routed_scaling_factor;

    if (const auto* gw = bundle.find("mtp.0.mlp.gate.weight")) {
        const auto shape = weights::effective_tensor_shape(*gw, 2);
        const bool is_gguf = (gw->source_container == weights::Container::gguf);
        const int64_t rows = shape.size() >= 2 ? (is_gguf ? shape[1] : shape[0])
                                               : (shape.empty() ? 0 : shape[0]);
        if (rows > 0) out->experts = static_cast<int>(rows);
    }
    if (const auto* w2 = bundle.find("mtp.0.mlp.experts.w2.weight")) {
        const auto shape = weights::effective_tensor_shape(*w2, 3);
        const bool is_gguf = (w2->source_container == weights::Container::gguf);
        if (shape.size() >= 3) {
            const int64_t inter = is_gguf ? shape[0] : shape[2];
            if (inter > 0) out->moe_inter = static_cast<int>(inter);
        }
    }
    out->top_k = std::min(out->top_k, out->experts);

    if (settings.max_active_experts > 0) {
        SEPPIA_CHECK(settings.max_active_experts >= out->top_k &&
                         settings.max_active_experts <= out->experts,
                     "deepseek::load_dspark_weights: max_active_experts out of range");
        if (settings.expert_profile_path.has_value()) {
            out->active_expert_ids =
                load_expert_profile(*settings.expert_profile_path, out->experts,
                                    settings.max_active_experts, out->profile_hash);
        } else {
            out->active_expert_ids.resize(static_cast<std::size_t>(settings.max_active_experts));
            for (int i = 0; i < settings.max_active_experts; ++i) {
                out->active_expert_ids[static_cast<std::size_t>(i)] = i;
            }
        }
        out->active_experts = settings.max_active_experts;
    } else {
        out->active_experts = out->experts;
    }

    out->main_proj = upload_dense(bundle, "mtp.main_proj.weight", out->gpu_bufs, stream);
    out->main_norm = upload_f32_tensor(bundle, "mtp.main_norm.weight", out->gpu_bufs, stream);
    out->final_norm = upload_f32_tensor(bundle, "mtp.norm.weight", out->gpu_bufs, stream);
    out->markov_w1 = upload_dense_bf16(bundle, "mtp.markov_w1.weight", out->gpu_bufs, stream);
    out->markov_w2 = upload_dense_bf16(bundle, "mtp.markov_w2.weight", out->gpu_bufs, stream);
    if (out->markov_w1.cols > 0) out->markov_rank = out->markov_w1.cols;
    out->conf_in_dim = dspark_conf_in_dim(out->hidden, out->markov_rank);
    const auto conf_dense = upload_dense_bf16(bundle, "mtp.conf_proj.weight", out->gpu_bufs, stream);
    if (conf_dense.data != nullptr) {
        SEPPIA_CHECK(static_cast<int64_t>(conf_dense.rows) * conf_dense.cols >= out->conf_in_dim,
                     "deepseek::load_dspark_weights: mtp.conf_proj.weight smaller than conf_in_dim");
    }
    out->conf_proj = static_cast<const __nv_bfloat16*>(conf_dense.data);

    out->layers.resize(static_cast<std::size_t>(out->num_layers));
    for (int l = 0; l < out->num_layers; ++l) {
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];
        const std::string p = "mtp." + std::to_string(l) + ".";
        lw.hc_attn_fn = upload_dense_bf16(bundle, p + "hc_attn.fn.weight", out->gpu_bufs, stream);
        lw.hc_attn_bias = upload_f32_tensor(bundle, p + "hc_attn.bias", out->gpu_bufs, stream);
        lw.hc_attn_scale = upload_f32_tensor(bundle, p + "hc_attn.scale", out->gpu_bufs, stream);
        lw.hc_ffn_fn = upload_dense_bf16(bundle, p + "hc_ffn.fn.weight", out->gpu_bufs, stream);
        lw.hc_ffn_bias = upload_f32_tensor(bundle, p + "hc_ffn.bias", out->gpu_bufs, stream);
        lw.hc_ffn_scale = upload_f32_tensor(bundle, p + "hc_ffn.scale", out->gpu_bufs, stream);
        lw.input_norm = upload_f32_tensor(bundle, p + "input_layernorm.weight", out->gpu_bufs, stream);
        lw.post_attn_norm =
            upload_f32_tensor(bundle, p + "post_attention_layernorm.weight", out->gpu_bufs, stream);
        lw.wq_a = upload_dense(bundle, p + "self_attn.wq_a.weight", out->gpu_bufs, stream);
        lw.q_norm = upload_f32_tensor(bundle, p + "self_attn.q_norm.weight", out->gpu_bufs, stream);
        lw.wq_b = upload_dense(bundle, p + "self_attn.wq_b.weight", out->gpu_bufs, stream);
        lw.wkv_a = upload_dense(bundle, p + "self_attn.wkv_a.weight", out->gpu_bufs, stream);
        lw.kv_norm = upload_f32_tensor(bundle, p + "self_attn.kv_norm.weight", out->gpu_bufs, stream);
        lw.wo_a = upload_dense(bundle, p + "self_attn.wo_a.weight", out->gpu_bufs, stream);
        lw.wo_b = upload_dense(bundle, p + "self_attn.wo_b.weight", out->gpu_bufs, stream);
        lw.attn_sink = upload_f32_tensor(bundle, p + "self_attn.attn_sink", out->gpu_bufs, stream);

        if (const auto* gw = bundle.find(p + "mlp.gate.weight")) {
            std::vector<std::byte> bf_bytes;
            if (gw->storage == weights::Storage::bf16) {
                bf_bytes = read_tensor_host(bundle, *gw);
            } else {
                const std::vector<float> vals = weights::read_tensor_f32(bundle, *gw);
                bf_bytes.resize(vals.size() * sizeof(uint16_t));
                auto* dst = reinterpret_cast<uint16_t*>(bf_bytes.data());
                for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
            }
            const std::size_t row_bytes = bf_bytes.size() / static_cast<std::size_t>(out->experts);
            if (!out->active_expert_ids.empty()) {
                lw.router_w = upload_pruned_rows_raw(bf_bytes.data(), row_bytes,
                                                     out->active_expert_ids, out->gpu_bufs, stream);
            } else {
                lw.router_w = upload_raw(out->gpu_bufs, bf_bytes.data(), bf_bytes.size(), stream);
            }
        }
        if (const auto* gb = bundle.find(p + "mlp.gate.e_score_correction_bias")) {
            auto raw = read_tensor_host(bundle, *gb);
            if (!out->active_expert_ids.empty()) {
                lw.router_bias = static_cast<const float*>(upload_pruned_rows_raw(
                    raw.data(), sizeof(float), out->active_expert_ids, out->gpu_bufs, stream));
            } else {
                lw.router_bias = static_cast<const float*>(
                    upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream));
            }
        }
        if (const auto* w13 = bundle.find(p + "mlp.experts.w13.weight")) {
            auto raw = read_tensor_host(bundle, *w13);
            const std::size_t exp_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            const auto efmt = weights::storage_to_quant_format(w13->storage);
            lw.experts.w13_format = efmt.value_or(weights::QuantFormat::bf16);
            lw.experts.gate_up = weights::GateUpLayout::split;
            lw.experts.w13 = !out->active_expert_ids.empty()
                                 ? upload_pruned_rows_raw(raw.data(), exp_bytes,
                                                          out->active_expert_ids, out->gpu_bufs,
                                                          stream)
                                 : upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
        }
        if (const auto* w2 = bundle.find(p + "mlp.experts.w2.weight")) {
            auto raw = read_tensor_host(bundle, *w2);
            const std::size_t exp_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            const auto efmt = weights::storage_to_quant_format(w2->storage);
            lw.experts.w2_format = efmt.value_or(weights::QuantFormat::bf16);
            lw.experts.w2 = !out->active_expert_ids.empty()
                                ? upload_pruned_rows_raw(raw.data(), exp_bytes,
                                                         out->active_expert_ids, out->gpu_bufs,
                                                         stream)
                                : upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
        }
    }

    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(out->num_layers));
    mix(static_cast<uint64_t>(out->active_experts));
    mix(static_cast<uint64_t>(out->top_k));
    mix(out->profile_hash);
    for (int32_t id : out->active_expert_ids) mix(static_cast<uint64_t>(id));
    out->weights_hash = h;

    cuda::sync_setup(stream);
    return out;
}

Dspark::Dspark(std::unique_ptr<DSparkWeights> weights,
                               const spec::SharedWeights& shared, const spec::Settings& settings,
                               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream)
    : weights_(std::move(weights)),
      shared_(shared),
      settings_(settings),
      facts_(facts),
      paths_(paths),
      max_draft_tokens_(std::clamp(settings.max_tokens > 0 ? settings.max_tokens : k_dspark_max_draft,
                                   1, k_dspark_max_draft)),
      main_stream_(stream),
      scratch_(dspark_scratch_bytes(*weights_)) {
    SEPPIA_CHECK(weights_ != nullptr, "deepseek::Dspark: null weights");
    const int tap_first = std::max(0, weights_->target_num_layers - 3);
    const int last_layer = std::max(0, weights_->target_num_layers - 1);
    tap_layers_ = {tap_first, std::min(tap_first + 1, last_layer),
                   std::min(tap_first + 2, last_layer)};
    fingerprint_ = weights_->weights_hash ^
                   (static_cast<uint64_t>(settings_.max_active_experts) * 0x9E3779B97F4A7C15ULL);

    side_stream_ = cuda::OwnedStream::create();
    fork_ev_ = cuda::Event::create();
    join_ev_ = cuda::Event::create();
    commit_done_ev_ = cuda::Event::create();

    const std::size_t ring_bytes =
        static_cast<std::size_t>(ring_slots_) *
        seppia::kernels::attn::mla::window_row_bytes(seppia::kernels::attn::mla::LatentKvFormat::fp8_fp4);
    window_rings_.resize(static_cast<std::size_t>(weights_->num_layers));
    for (auto& r : window_rings_) {
        r = cuda::DeviceBuffer(ring_bytes);
        if (stream != nullptr) CUDA_CHECK(cudaMemsetAsync(r.data(), 0, ring_bytes, stream));
    }

    const std::size_t tap_row_bytes =
        static_cast<std::size_t>(weights_->hidden) * 3u * sizeof(__nv_bfloat16);
    tap_ring_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_tap_ring_rows) * tap_row_bytes);
    tap_committed_dev_ = cuda::DeviceBuffer(tap_row_bytes);

    hcout_pre_norm_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                             weights_->hidden * sizeof(__nv_bfloat16));
    hcout_post_norm_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                              weights_->hidden * sizeof(__nv_bfloat16));
    logits_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                     weights_->vocab * sizeof(float));
    prop_tokens_dev_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) * sizeof(int32_t));
    prop_conf_dev_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) * sizeof(float));
    prop_count_dev_ = cuda::DeviceBuffer(sizeof(int32_t));
    sparse_ids_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                         k_dspark_sparse_k * sizeof(int32_t));
    sparse_probs_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                           k_dspark_sparse_k * sizeof(float));
    markov_feat_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dspark_max_draft) *
                                          weights_->markov_rank * sizeof(__nv_bfloat16));

    init_meta_storage();
    if (shared_.q8_workspace_dev == nullptr ||
        shared_.q8_workspace_bytes < seppia::kernels::dense::q8_workspace_bytes()) {
        q8_workspace_owned_ = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
        seppia::kernels::dense::init_q8_workspace(q8_workspace_owned_.data(),
                                          q8_workspace_owned_.bytes(), stream);
        shared_.q8_workspace_dev = q8_workspace_owned_.data();
        shared_.q8_workspace_bytes = q8_workspace_owned_.bytes();
    }
    if (stream != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(tap_ring_dev_.data(), 0, tap_ring_dev_.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(tap_committed_dev_.data(), 0, tap_committed_dev_.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(prop_count_dev_.data(), 0, sizeof(int32_t), stream));
    }
    if (weights_->conf_proj == nullptr) {
        std::array<float, k_dspark_max_draft> ones;
        ones.fill(1.0f);
        CUDA_CHECK(cudaMemcpyAsync(prop_conf_dev_.data(), ones.data(),
                                   ones.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    }
}

Dspark::~Dspark() noexcept {
    if (meta_inflight_ && meta_h2d_ev_) {
        cuda::drain_teardown(meta_h2d_ev_);
        meta_inflight_ = false;
    }
    if (main_stream_ != nullptr) cuda::drain_teardown(main_stream_);
    if (side_stream_.get() != nullptr) cuda::drain_teardown(side_stream_.get());
}

void Dspark::init_meta_storage() {
    meta_h2d_ev_ = cuda::Event::create(cudaEventDisableTiming);
    meta_inflight_ = false;
    if (auto m = cuda::try_map(sizeof(DSparkStepMeta)); m.has_value()) {
        mapped_meta_ = std::move(*m);
        return;
    }
    if (!noted_unmapped_meta_) {
        perf::state().note("dspark_unmapped_meta", "mapped host budget exhausted; using async H2D");
        noted_unmapped_meta_ = true;
    }
    if (auto p = cuda::try_pin(sizeof(DSparkStepMeta)); p.has_value()) {
        pinned_meta_ = std::move(*p);
    }
    meta_dev_ = cuda::DeviceBuffer(sizeof(DSparkStepMeta));
}


}  // namespace seppia::models::deepseek
