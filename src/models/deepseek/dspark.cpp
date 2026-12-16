#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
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
namespace {

kernels::attn::mla::RopeSpec dspark_rope_spec() noexcept {
    return kernels::attn::mla::RopeSpec{
        .theta = k_rope_theta_local,
        .rotary_dim = k_rope_dim,
        .scale = 1.0f,
        .yarn_attn_scale = 1.0f,
        .yarn_beta_fast = k_yarn_beta_fast,
        .yarn_beta_slow = k_yarn_beta_slow,
        .orig_max_pos = 0,
    };
}

std::size_t dspark_scratch_bytes(const DSparkWeights& w) noexcept {
    const std::size_t h = static_cast<std::size_t>(w.hidden);
    const std::size_t blk = static_cast<std::size_t>(k_dspark_block_size);
    const std::size_t base =
        blk * h * 32u * sizeof(__nv_bfloat16) +
        blk * static_cast<std::size_t>(w.q_heads) * static_cast<std::size_t>(w.head_dim) * 8u +
        static_cast<std::size_t>(k_dspark_block_size) * static_cast<std::size_t>(w.experts) *
            sizeof(float) +
        kernels::blas::k_default_workspace_bytes;
    return std::max<std::size_t>(base, std::size_t{32} << 20);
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

std::vector<std::byte> read_tensor_host(const checkpoint::Bundle& bundle,
                                        const checkpoint::TensorInfo& entry) {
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

const float* upload_f32_tensor(const checkpoint::Bundle& bundle, const std::string& name,
                               std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return nullptr;
    const auto f32 = bundle.read_f32(name);
    return static_cast<const float*>(
        upload_raw(bufs, f32.data(), f32.size() * sizeof(float), stream));
}

weights::Dense upload_dense_bf16(const checkpoint::Bundle& bundle, const std::string& name,
                                 std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return {};
    auto raw = read_tensor_host(bundle, *e);
    weights::Dense d{};
    d.rows = e->shape.size() >= 1 ? static_cast<int>(e->shape[0]) : 1;
    d.cols = e->shape.size() >= 2 ? static_cast<int>(e->shape[1]) : 1;
    d.format = weights::DenseFormat::bf16;
    if (e->storage == weights::Storage::bf16) {
        d.data = upload_raw(bufs, raw.data(), raw.size(), stream);
    } else if (e->storage == weights::Storage::f32) {
        const std::size_t n = raw.size() / 4;
        std::vector<uint16_t> bf(n);
        for (std::size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, raw.data() + i * 4, 4);
            bf[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        d.data = upload_raw(bufs, bf.data(), bf.size() * 2, stream);
    }
    return d;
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
        auto j = nlohmann::json::parse(text);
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
                                                   const draft::Settings& settings,
                                                   const gpu::Facts& /*facts*/, Stream stream) {
    checkpoint::Bundle bundle(weights_path);
    auto out = std::make_unique<DSparkWeights>();
    out->num_layers =
        cfg.num_nextn_predict_layers > 0 ? cfg.num_nextn_predict_layers : k_mtp_layers;
    out->hidden = cfg.hidden > 0 ? cfg.hidden : k_hidden_dim;
    out->vocab = cfg.vocab_size > 0 ? cfg.vocab_size : k_vocab_size;
    out->experts = k_mtp_experts;
    out->top_k = k_mtp_top_k;
    out->head_dim = cfg.head_dim > 0 ? cfg.head_dim : k_head_dim;
    out->q_heads = cfg.q_heads > 0 ? cfg.q_heads : k_q_heads;
    out->q_lora_rank = cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank;
    out->o_lora_rank = cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank;
    out->o_groups = cfg.o_groups > 0 ? cfg.o_groups : k_o_groups;
    out->hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    out->rms_eps = cfg.rms_norm_eps > 0.0f ? cfg.rms_norm_eps : k_rms_norm_eps;
    out->swiglu_limit = cfg.swiglu_limit > 0.0f ? cfg.swiglu_limit : k_swiglu_limit;
    out->routed_scaling_factor =
        cfg.routed_scaling_factor > 0.0f ? cfg.routed_scaling_factor : k_routed_scaling_factor;

    if (const auto* gw = bundle.find("mtp.0.mlp.gate.weight")) {
        if (!gw->shape.empty() && gw->shape[0] > 0) {
            out->experts = static_cast<int>(gw->shape[0]);
        }
    }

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

    out->main_proj = upload_dense_bf16(bundle, "mtp.main_proj.weight", out->gpu_bufs, stream);
    out->main_norm = upload_f32_tensor(bundle, "mtp.main_norm.weight", out->gpu_bufs, stream);
    out->final_norm = upload_f32_tensor(bundle, "mtp.norm.weight", out->gpu_bufs, stream);
    out->markov_w1 = upload_dense_bf16(bundle, "mtp.markov_w1.weight", out->gpu_bufs, stream);
    out->markov_w2 = upload_dense_bf16(bundle, "mtp.markov_w2.weight", out->gpu_bufs, stream);
    if (out->markov_w1.cols > 0) out->markov_rank = out->markov_w1.cols;
    const auto conf_dense = upload_dense_bf16(bundle, "mtp.conf_proj.weight", out->gpu_bufs, stream);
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
        lw.wq_a = upload_dense_bf16(bundle, p + "self_attn.wq_a.weight", out->gpu_bufs, stream);
        lw.q_norm = upload_f32_tensor(bundle, p + "self_attn.q_norm.weight", out->gpu_bufs, stream);
        lw.wq_b = upload_dense_bf16(bundle, p + "self_attn.wq_b.weight", out->gpu_bufs, stream);
        lw.wkv_a = upload_dense_bf16(bundle, p + "self_attn.wkv_a.weight", out->gpu_bufs, stream);
        lw.kv_norm = upload_f32_tensor(bundle, p + "self_attn.kv_norm.weight", out->gpu_bufs, stream);
        lw.wo_a = upload_dense_bf16(bundle, p + "self_attn.wo_a.weight", out->gpu_bufs, stream);
        lw.wo_b = upload_dense_bf16(bundle, p + "self_attn.wo_b.weight", out->gpu_bufs, stream);
        lw.attn_sink = upload_f32_tensor(bundle, p + "self_attn.attn_sink", out->gpu_bufs, stream);

        if (const auto* gw = bundle.find(p + "mlp.gate.weight")) {
            auto raw = read_tensor_host(bundle, *gw);
            const std::size_t row_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            if (!out->active_expert_ids.empty()) {
                lw.router_w = upload_pruned_rows_raw(raw.data(), row_bytes, out->active_expert_ids,
                                                     out->gpu_bufs, stream);
            } else {
                lw.router_w = upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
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
            lw.experts.w13_format = weights::ExpertFormat::bf16;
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
            lw.experts.w2_format = weights::ExpertFormat::bf16;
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

DeepSeekDSpark::DeepSeekDSpark(std::unique_ptr<DSparkWeights> weights,
                               const draft::SharedWeights& shared, const draft::Settings& settings,
                               const gpu::Facts& facts, const gpu::Paths& paths,
                               bool use_cuda_graphs, Stream stream)
    : weights_(std::move(weights)),
      shared_(shared),
      settings_(settings),
      facts_(facts),
      paths_(paths),
      use_cuda_graphs_(use_cuda_graphs),
      max_draft_tokens_(std::clamp(settings.max_tokens > 0 ? settings.max_tokens : k_dspark_max_draft,
                                   1, k_dspark_max_draft)),
      main_stream_(stream),
      scratch_(dspark_scratch_bytes(*weights_)) {
    SEPPIA_CHECK(weights_ != nullptr, "deepseek::DeepSeekDSpark: null weights");
    fingerprint_ = weights_->weights_hash ^
                   (static_cast<uint64_t>(settings_.max_active_experts) * 0x9E3779B97F4A7C15ULL);

    side_stream_ = cuda::OwnedStream::create();
    fork_ev_ = cuda::Event::create();
    join_ev_ = cuda::Event::create();
    commit_done_ev_ = cuda::Event::create();

    const std::size_t ring_bytes =
        static_cast<std::size_t>(ring_slots_) *
        kernels::attn::mla::window_row_bytes(kernels::attn::mla::LatentKvFormat::fp8_fp4);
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
    if (stream != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(tap_ring_dev_.data(), 0, tap_ring_dev_.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(tap_committed_dev_.data(), 0, tap_committed_dev_.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(prop_count_dev_.data(), 0, sizeof(int32_t), stream));
    }
}

DeepSeekDSpark::~DeepSeekDSpark() noexcept {
    if (main_stream_ != nullptr) cuda::drain_teardown(main_stream_);
    if (side_stream_.get() != nullptr) cuda::drain_teardown(side_stream_.get());
    graphs_.clear();
}

void DeepSeekDSpark::init_meta_storage() {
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

void DeepSeekDSpark::upload_step_meta(const DSparkStepMeta& meta, Stream stream) {
    if (mapped_meta_) {
        std::memcpy(mapped_meta_.data(), &meta, sizeof(meta));
        return;
    }
    if (pinned_meta_) {
        std::memcpy(pinned_meta_.data(), &meta, sizeof(meta));
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), pinned_meta_.data(), sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    } else {
        pageable_meta_ = meta;
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), &pageable_meta_, sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    }
}

draft::Proposal DeepSeekDSpark::proposal_buffers() const noexcept {
    return draft::Proposal{
        .mode = draft::Mode::distribution,
        .tokens_dev = static_cast<const int32_t*>(prop_tokens_dev_.data()),
        .logits_dev = static_cast<const float*>(logits_dev_.data()),
        .confidences_dev = static_cast<const float*>(prop_conf_dev_.data()),
        .count_dev = static_cast<const int32_t*>(prop_count_dev_.data()),
        .logits_stride_elems = weights_->vocab,
        .max_tokens = max_draft_tokens_,
        .host_count = max_draft_tokens_,
        .sparse_ids_dev = static_cast<const int32_t*>(sparse_ids_dev_.data()),
        .sparse_probs_dev = static_cast<const float*>(sparse_probs_dev_.data()),
        .sparse_stride_elems = k_dspark_sparse_k,
        .sparse_k_elems = k_dspark_sparse_k,
        .tree_spec_dev = nullptr,
    };
}

void DeepSeekDSpark::reset(Stream stream) {
    ctx_tokens_.clear();
    staged_base_pos_ = 0;
    staged_rows_ = 0;
    committed_pos_ = 0;
    commit_ev_recorded_ = false;
    for (auto& r : window_rings_) {
        CUDA_CHECK(cudaMemsetAsync(r.data(), 0, r.bytes(), stream));
    }
    CUDA_CHECK(cudaMemsetAsync(tap_ring_dev_.data(), 0, tap_ring_dev_.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(tap_committed_dev_.data(), 0, tap_committed_dev_.bytes(), stream));
}

void DeepSeekDSpark::stage_taps(const __nv_bfloat16* taps_bf16_dev, int n_rows, int base_pos,
                                Stream stream) {
    if (n_rows <= 0 || taps_bf16_dev == nullptr) return;
    Stream st = side_stream_.get() != nullptr ? side_stream_.get() : stream;
    if (st != stream) {
        if (commit_ev_recorded_) {
            CUDA_CHECK(cudaStreamWaitEvent(st, commit_done_ev_.get(), 0));
        }
        fork_ev_.record(stream);
        CUDA_CHECK(cudaStreamWaitEvent(st, fork_ev_.get(), 0));
    }
    const int row_elems = weights_->hidden * 3;
    const int start_slot = base_pos % k_dspark_tap_ring_rows;
    dk::copy_tap_rows_to_ring(taps_bf16_dev, static_cast<__nv_bfloat16*>(tap_ring_dev_.data()),
                              start_slot, n_rows, row_elems, k_dspark_tap_ring_rows, st);
    if (st != stream) {
        join_ev_.record(st);
        CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev_.get(), 0));
    }
    staged_base_pos_ = base_pos;
    staged_rows_ = n_rows;
}

void DeepSeekDSpark::commit_taps(int pos0, int n_acc, Stream stream) {
    if (n_acc <= 0) return;
    const int last_pos = pos0 + n_acc - 1;
    const int slot = last_pos % k_dspark_tap_ring_rows;
    const int row_elems = weights_->hidden * 3;
    dk::copy_ring_to_linear(static_cast<const __nv_bfloat16*>(tap_ring_dev_.data()),
                            static_cast<__nv_bfloat16*>(tap_committed_dev_.data()), slot, 1,
                            row_elems, k_dspark_tap_ring_rows, stream);
    commit_done_ev_.record(stream);
    commit_ev_recorded_ = true;
    committed_pos_ = pos0 + n_acc;
}

void DeepSeekDSpark::forget_from(int pos) noexcept {
    if (pos < 0) pos = 0;
    if (pos < committed_pos_) committed_pos_ = pos;
    if (pos < staged_base_pos_ + staged_rows_) {
        staged_rows_ = std::max(0, pos - staged_base_pos_);
    }
    if (static_cast<std::size_t>(pos) < ctx_tokens_.size()) {
        ctx_tokens_.resize(static_cast<std::size_t>(pos));
    }
}

void DeepSeekDSpark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                 int start_token_pos, Stream stream) {
    if (start_token_pos == 0) ctx_tokens_.clear();
    ctx_tokens_.insert(ctx_tokens_.end(), tokens.begin(), tokens.end());
    if (taps_bf16_dev != nullptr && !tokens.empty()) {
        const int n = static_cast<int>(tokens.size());
        const int keep = std::min(n, k_dspark_tap_ring_rows);
        const int row_elems = weights_->hidden * 3;
        const auto* tail_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev) +
                                static_cast<std::size_t>(n - keep) * row_elems;
        stage_taps(tail_taps, keep, start_token_pos + n - keep, stream);
        commit_taps(start_token_pos + n - keep, keep, stream);
    }
}

void DeepSeekDSpark::run_block_body(int pos_base, int n_out, const __nv_bfloat16* anchor_tap_bf16,
                                    Stream stream) {
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
    auto frame = c.scope();

    const int blk = std::min(k_dspark_block_size, n_out + 1);
    const int hidden = weights_->hidden;
    const int hc_count = weights_->hc_count;
    const auto* meta_ptr = static_cast<const DSparkStepMeta*>(
        mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());

    auto block_toks = c.alloc<int32_t>(blk, 1);
    dk::fill_block_tokens(&meta_ptr->anchor_token, k_dspark_noise_token_id, blk, block_toks.data,
                          stream);

    auto emb = c.alloc<__nv_bfloat16>(blk, hidden);
    if (shared_.embed.data != nullptr) {
        nn::Embedding emb_op{.table = shared_.embed};
        emb_op.forward(c, block_toks.data, blk, emb);
    } else {
        CUDA_CHECK(cudaMemsetAsync(emb.data, 0,
                                   static_cast<std::size_t>(blk) * hidden * sizeof(__nv_bfloat16),
                                   stream));
    }

    if (weights_->main_proj.data != nullptr && anchor_tap_bf16 != nullptr) {
        auto main_h = c.alloc<__nv_bfloat16>(1, hidden);
        nn::Linear mp{.w = weights_->main_proj, .facts = &facts_, .paths = &paths_};
        nn::Tensor<const __nv_bfloat16> tap_in{anchor_tap_bf16, 1, hidden * 3};
        mp.forward(c, tap_in, main_h);
        if (weights_->main_norm != nullptr) {
            kernels::norm::rms_norm(main_h.data, weights_->main_norm, 1, hidden, weights_->rms_eps,
                                    main_h.data, stream);
        }
        dk::add_main_hidden_bf16(emb.data, main_h.data, hidden, stream);
    }

    auto x_a = c.alloc<__nv_bfloat16>(blk * hc_count, hidden);
    auto x_b = c.alloc<__nv_bfloat16>(blk * hc_count, hidden);
    auto pre_a = c.alloc<float>(blk, hc_count);
    auto pre_b = c.alloc<float>(blk, hc_count);
    auto post_mix = c.alloc<float>(blk, hc_count);
    auto comb_mix = c.alloc<float>(blk, hc_count * hc_count);
    auto sub_in = c.alloc<__nv_bfloat16>(blk, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(blk, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(blk, hidden);

    ek::repeat_streams_bf16(emb.data, x_a.data, blk, hidden, hc_count, stream);
    ek::init_pre_mix_f32(pre_a.data, blk, hc_count, stream);

    const kernels::norm::mhc::Params mhc_params{
        .hidden = hidden,
        .hc_count = hc_count,
        .sinkhorn_iters = k_hc_sinkhorn_iters,
        .rms_eps = k_mhc_rms_eps,
        .sinkhorn_eps = k_hc_eps,
    };

    for (int l = 0; l < weights_->num_layers; ++l) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(l)];
        const bool is_last = (l + 1 == weights_->num_layers);
        const int live_rows = is_last ? std::min(blk, n_out) : blk;
        const int row_off = is_last && blk > n_out ? 1 : 0;

        kernels::norm::mhc::compute_mixes(x_a.data, blk, lw.hc_attn_fn.data, lw.hc_attn_scale,
                                          lw.hc_attn_bias, pre_b.data, post_mix.data, comb_mix.data,
                                          mhc_params, stream);
        kernels::norm::mhc::pre_collapse(x_a.data, pre_a.data, blk, hidden, hc_count, sub_in.data,
                                         stream);
        kernels::norm::rms_norm(sub_in.data, lw.input_norm, blk, hidden, weights_->rms_eps,
                                norm_in.data, stream);

        nn::DualLatentAttention attn{};
        attn.wq_a = lw.wq_a;
        attn.wq_b = lw.wq_b;
        attn.wkv_a = lw.wkv_a;
        attn.wo_a = lw.wo_a;
        attn.wo_b = lw.wo_b;
        attn.q_norm_w = lw.q_norm;
        attn.kv_norm_w = lw.kv_norm;
        attn.attn_sink = lw.attn_sink;
        attn.facts = &facts_;
        attn.paths = &paths_;
        attn.rope = dspark_rope_spec();
        attn.hidden = hidden;
        attn.q_heads = weights_->q_heads;
        attn.head_dim = weights_->head_dim;
        attn.rope_dim = k_rope_dim;
        attn.q_lora_rank = weights_->q_lora_rank;
        attn.o_lora_rank = weights_->o_lora_rank;
        attn.o_groups = weights_->o_groups;
        attn.window_size = k_window_tokens;
        attn.rms_eps = weights_->rms_eps;
        attn.is_kv_source = false;
        attn.is_index_source = false;
        attn.is_bidirectional_block = true;

        nn::DualLatentCacheView cache_view{};
        cache_view.window_ring = window_rings_[static_cast<std::size_t>(l)].data();
        cache_view.ring_slots = ring_slots_;
        cache_view.kv_format = kernels::attn::mla::LatentKvFormat::fp8_fp4;

        attn.forward(c, norm_in, pos_base, nullptr, cache_view, sub_out, nullptr,
                     nullptr, true);

        kernels::norm::mhc::post_expand(sub_out.data, x_a.data, post_mix.data, comb_mix.data, blk,
                                        hidden, hc_count, x_b.data, stream);

        kernels::norm::mhc::compute_mixes(x_b.data, blk, lw.hc_ffn_fn.data, lw.hc_ffn_scale,
                                          lw.hc_ffn_bias, pre_a.data, post_mix.data, comb_mix.data,
                                          mhc_params, stream);
        kernels::norm::mhc::pre_collapse(x_b.data, pre_b.data, blk, hidden, hc_count, sub_in.data,
                                         stream);

        nn::Tensor<__nv_bfloat16> live_norm{norm_in.data + static_cast<std::size_t>(row_off) * hidden,
                                            live_rows, hidden};
        nn::Tensor<__nv_bfloat16> live_sub{sub_out.data + static_cast<std::size_t>(row_off) * hidden,
                                           live_rows, hidden};
        kernels::norm::rms_norm(sub_in.data + static_cast<std::size_t>(row_off) * hidden,
                                lw.post_attn_norm, live_rows, hidden, weights_->rms_eps,
                                live_norm.data, stream);

        if (lw.experts.w13 != nullptr && lw.router_w != nullptr) {
            nn::MoE moe{};
            moe.experts = lw.experts;
            moe.router_w = static_cast<const __nv_bfloat16*>(lw.router_w);
            moe.router_bias = lw.router_bias;
            moe.facts = &facts_;
            moe.paths = &paths_;
            moe.shape = kernels::moe::Shape{
                .hidden = hidden,
                .inter = k_moe_inter_dim,
                .experts = weights_->active_experts,
                .top_k = weights_->top_k,
                .softcap_act = false,
                .swiglu_limit = weights_->swiglu_limit,
            };
            moe.router_score = RouterScore::softplus_sqrt;
            moe.routed_scaling_factor = weights_->routed_scaling_factor;

            auto r_logits = c.alloc<float>(live_rows, weights_->active_experts);
            auto r_idx = c.alloc<int32_t>(live_rows, weights_->top_k);
            auto r_wts = c.alloc<float>(live_rows, weights_->top_k);
            auto r_out_f32 = c.alloc<float>(live_rows, hidden);
            auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
            kernels::blas::bf16_gemm(live_norm.data, hidden, lw.router_w, hidden, r_logits.data,
                                     weights_->active_experts, true, live_rows,
                                     weights_->active_experts, hidden, blas_ws.data, blas_ws.bytes,
                                     stream, paths_.prefill_gemm, facts_.sms);
            kernels::moe::topk(r_logits.data, lw.router_bias, live_rows, r_idx.data, r_wts.data,
                               nullptr, stream, moe.shape, RouterScore::softplus_sqrt,
                               weights_->routed_scaling_factor);
            moe.decode(c, live_norm, r_idx.data, r_wts.data, nullptr, nullptr,
                       r_out_f32.data);
            kernels::norm::f32_to_bf16(r_out_f32.data, live_sub.data,
                                       static_cast<std::size_t>(live_rows) * hidden, stream);
        } else {
            CUDA_CHECK(cudaMemsetAsync(
                live_sub.data, 0,
                static_cast<std::size_t>(live_rows) * hidden * sizeof(__nv_bfloat16), stream));
        }

        if (is_last && row_off > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                sub_out.data, 0, static_cast<std::size_t>(row_off) * hidden * sizeof(__nv_bfloat16),
                stream));
        }
        kernels::norm::mhc::post_expand(sub_out.data, x_b.data, post_mix.data, comb_mix.data, blk,
                                        hidden, hc_count, x_a.data, stream);
    }

    const int out_off = (blk > n_out) ? 1 : 0;
    kernels::norm::mhc::pre_collapse(
        x_a.data + static_cast<std::size_t>(out_off) * hc_count * hidden,
        pre_a.data + static_cast<std::size_t>(out_off) * hc_count, n_out, hidden, hc_count,
        hcout_pre_norm_dev_.data(), stream);

    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(hcout_pre_norm_dev_.data()),
                            weights_->final_norm, n_out, hidden, weights_->rms_eps,
                            static_cast<__nv_bfloat16*>(hcout_post_norm_dev_.data()), stream);
}

void DeepSeekDSpark::run_block_head(int pos_base, int n_out, float temperature, uint64_t seed,
                                    Stream stream) {
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
    auto frame = c.scope();

    const int vocab = weights_->vocab;
    const int hidden = weights_->hidden;
    const auto* meta_ptr = static_cast<const DSparkStepMeta*>(
        mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());

    if (shared_.unembed.data != nullptr) {
        nn::LmHead head{.w = shared_.unembed, .facts = &facts_, .paths = &paths_};
        nn::Tensor<const __nv_bfloat16> h_in{
            static_cast<const __nv_bfloat16*>(hcout_post_norm_dev_.data()), n_out, hidden};
        nn::Tensor<float> l_out{static_cast<float*>(logits_dev_.data()), n_out, vocab};
        head.forward(c, h_in, l_out);
    } else {
        CUDA_CHECK(cudaMemsetAsync(
            logits_dev_.data(), 0, static_cast<std::size_t>(n_out) * vocab * sizeof(float),
            stream));
    }

    auto* prop_toks = static_cast<int32_t*>(prop_tokens_dev_.data());
    auto* mfeat_base = static_cast<__nv_bfloat16*>(markov_feat_dev_.data());
    CUDA_CHECK(cudaMemsetAsync(mfeat_base, 0, markov_feat_dev_.bytes(), stream));

    for (int r = 0; r < n_out; ++r) {
        const int32_t* prev_tok = (r == 0) ? &meta_ptr->anchor_token : (prop_toks + (r - 1));
        float* row_logits = static_cast<float*>(logits_dev_.data()) +
                            static_cast<std::size_t>(r) * vocab;
        __nv_bfloat16* row_feat = mfeat_base + static_cast<std::size_t>(r) * weights_->markov_rank;
        if (weights_->markov_w1.data != nullptr && weights_->markov_w2.data != nullptr) {
            dk::markov_adjust_logits(row_logits, prev_tok,
                                     static_cast<const __nv_bfloat16*>(weights_->markov_w1.data),
                                     static_cast<const __nv_bfloat16*>(weights_->markov_w2.data),
                                     vocab, weights_->markov_rank, row_feat, stream);
        }
        dk::sample_sparse_gumbel(row_logits, vocab, r, k_dspark_sparse_k, temperature, seed,
                                 pos_base, prop_toks,
                                 static_cast<int32_t*>(sparse_ids_dev_.data()),
                                 static_cast<float*>(sparse_probs_dev_.data()), stream);
    }

    if (weights_->conf_proj != nullptr) {
        Stream conf_st = side_stream_.get() != nullptr ? side_stream_.get() : stream;
        if (conf_st != stream) {
            fork_ev_.record(stream);
            CUDA_CHECK(cudaStreamWaitEvent(conf_st, fork_ev_.get(), 0));
        }
        dk::eval_conf_pre_norm(static_cast<const __nv_bfloat16*>(hcout_pre_norm_dev_.data()),
                               mfeat_base, weights_->conf_proj, hidden, weights_->markov_rank,
                               n_out, static_cast<float*>(prop_conf_dev_.data()), conf_st);
        if (conf_st != stream) {
            join_ev_.record(conf_st);
            CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev_.get(), 0));
        }
    } else {
        std::vector<float> ones(static_cast<std::size_t>(n_out), 1.0f);
        CUDA_CHECK(cudaMemcpyAsync(prop_conf_dev_.data(), ones.data(),
                                   ones.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    CUDA_CHECK(cudaMemcpyAsync(prop_count_dev_.data(), &n_out, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

draft::Proposal DeepSeekDSpark::propose(int32_t anchor_token, int token_pos, float temperature,
                                        uint64_t seed, Stream stream) {
    const DSparkStepMeta meta{
        .anchor_token = anchor_token,
        .pos = token_pos,
        .n_out = max_draft_tokens_,
        .ring_slots = ring_slots_,
        .temperature = temperature,
        .seed = seed,
    };
    upload_step_meta(meta, stream);
    run_block_body(token_pos, max_draft_tokens_,
                   static_cast<const __nv_bfloat16*>(tap_committed_dev_.data()), stream);
    run_block_head(token_pos, max_draft_tokens_, temperature, seed, stream);
    return proposal_buffers();
}

draft::Proposal DeepSeekDSpark::advance(std::span<const int32_t> verified_tokens,
                                        const int32_t* /*verified_tokens_dev*/,
                                        const uint16_t* verified_taps_bf16_dev,
                                        int first_verified_pos, float temperature, uint64_t seed,
                                        Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "deepseek::DeepSeekDSpark::advance: empty verified");
    const int n_acc = static_cast<int>(verified_tokens.size());
    if (verified_taps_bf16_dev != nullptr) {
        stage_taps(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), n_acc,
                   first_verified_pos, stream);
        commit_taps(first_verified_pos, n_acc, stream);
    }
    ctx_tokens_.insert(ctx_tokens_.end(), verified_tokens.begin(), verified_tokens.end());
    return propose(verified_tokens.back(), first_verified_pos + n_acc, temperature, seed, stream);
}

void DeepSeekDSpark::finish_round(std::span<const int32_t> accepted_tokens,
                                  const int32_t* /*accepted_tokens_dev*/,
                                  const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                  Stream stream) {
    if (accepted_tokens.empty()) return;
    const int n_acc = static_cast<int>(accepted_tokens.size());
    if (verified_taps_bf16_dev != nullptr) {
        stage_taps(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), n_acc,
                   first_accepted_pos, stream);
        commit_taps(first_accepted_pos, n_acc, stream);
    }
    ctx_tokens_.insert(ctx_tokens_.end(), accepted_tokens.begin(), accepted_tokens.end());
}

void DeepSeekDSpark::save_checkpoint(Stream stream) {
    ckpt_committed_pos_ = committed_pos_;
    ckpt_rings_.resize(window_rings_.size());
    for (std::size_t i = 0; i < window_rings_.size(); ++i) {
        ckpt_rings_[i].resize(window_rings_[i].bytes());
        CUDA_CHECK(cudaMemcpyAsync(ckpt_rings_[i].data(), window_rings_[i].data(),
                                   window_rings_[i].bytes(), cudaMemcpyDeviceToHost, stream));
    }
    cuda::sync_download(stream);
}

void DeepSeekDSpark::restore_checkpoint(Stream stream) {
    committed_pos_ = ckpt_committed_pos_;
    for (std::size_t i = 0; i < window_rings_.size() && i < ckpt_rings_.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(window_rings_[i].data(), ckpt_rings_[i].data(),
                                   ckpt_rings_[i].size(), cudaMemcpyHostToDevice, stream));
    }
}

std::vector<ConstDeviceSpan> DeepSeekDSpark::checkpoint_read_spans() const {
    std::vector<ConstDeviceSpan> spans;
    spans.reserve(window_rings_.size() + 1);
    for (const auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    spans.push_back({tap_committed_dev_.data(), tap_committed_dev_.bytes()});
    return spans;
}

std::vector<DeviceSpan> DeepSeekDSpark::checkpoint_write_spans() {
    std::vector<DeviceSpan> spans;
    spans.reserve(window_rings_.size() + 1);
    for (auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    spans.push_back({tap_committed_dev_.data(), tap_committed_dev_.bytes()});
    return spans;
}

bool DeepSeekDSpark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream /*stream*/) {
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    committed_pos_ = static_cast<int>(ctx_tokens.size());
    return true;
}

}  // namespace seppia::models::deepseek
