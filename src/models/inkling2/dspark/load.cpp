#include "spec/round.h"
#include "spec/suffix.h"
#include "models/inkling2/dspark.h"

#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/uploader.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/os.h"
#include "core/perf.h"
#include "weights/bundle.h"
#include "kernels/dense/dense.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
using namespace seppia::spec;
namespace {

constexpr uint32_t k_shortlist_ranks[] = {
#include "models/inkling2/shortlist.inc"
};
static_assert(std::size(k_shortlist_ranks) >= static_cast<std::size_t>(Dspark::k_shortlist_rows));

namespace kd = seppia::models::inkling2::kernels;
namespace kdense = seppia::kernels::dense;

constexpr std::size_t k_heap_va_reserve_bytes = std::size_t{2} << 30;
constexpr int k_special_token_begin = 199990;

std::filesystem::path find_dspark_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const fs::path mtp = dir / "mtp.safetensors";
    if (fs::is_regular_file(mtp)) return mtp;

    std::vector<fs::path> ggufs;
    std::error_code ec;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string lower = parse::ascii_lower(os::path_utf8(entry.path().filename()));
        if (lower.starts_with("dspark-") && lower.ends_with(".gguf")) {
            ggufs.push_back(entry.path());
        }
    }
    if (!ggufs.empty()) {
        std::sort(ggufs.begin(), ggufs.end());
        return ggufs.front();
    }
    return {};
}

std::filesystem::path resolve_weights_file(const Settings& settings,
                                           const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (settings.weights_path.has_value()) {
        const fs::path& explicit_path = *settings.weights_path;
        if (fs::is_directory(explicit_path)) {
            if (fs::path found = find_dspark_in_dir(explicit_path); !found.empty()) return found;
            throw std::runtime_error("spec::dspark: no mtp.safetensors or dspark-*.gguf in " +
                                     os::path_utf8(explicit_path));
        }
        if (!fs::is_regular_file(explicit_path)) {
            throw std::runtime_error("spec::dspark: weights file not found: " +
                                     os::path_utf8(explicit_path));
        }
        return explicit_path;
    }

    const fs::path search_dir =
        fs::is_directory(model_path) ? model_path : model_path.parent_path();
    if (!search_dir.empty()) {
        if (fs::path found = find_dspark_in_dir(search_dir); !found.empty()) return found;
        const fs::path parent_dir = search_dir.parent_path();
        if (!parent_dir.empty() && parent_dir != search_dir) {
            if (fs::path found = find_dspark_in_dir(parent_dir); !found.empty()) return found;
        }
    }
    throw std::runtime_error(
        "spec::dspark: unable to locate mtp.safetensors or dspark-*.gguf near " +
        os::path_utf8(model_path));
}

bool shape_matches(const weights::checkpoint::Bundle&, const weights::checkpoint::TensorInfo& info,
                   const std::vector<int64_t>& expected_row_major) {
    return weights::tensor_shape_matches(info, expected_row_major);
}

int64_t tensor_rows(const weights::checkpoint::Bundle&, const weights::checkpoint::TensorInfo& info) {
    const std::span<const int64_t> shape = weights::effective_tensor_shape(info, 2);
    SEPPIA_CHECK(shape.size() == 2, "spec::dspark: expected 2D tensor");
    return info.source_container == weights::Container::gguf ? shape[1] : shape[0];
}

int64_t tensor_cols(const weights::checkpoint::Bundle&, const weights::checkpoint::TensorInfo& info) {
    const std::span<const int64_t> shape = weights::effective_tensor_shape(info, 2);
    SEPPIA_CHECK(shape.size() == 2, "spec::dspark: expected 2D tensor");
    return info.source_container == weights::Container::gguf ? shape[0] : shape[1];
}

void stage_bf16_upload(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& info,
                       void* dst_dev, std::vector<cuda::UploadSlice>& slices,
                       std::vector<std::vector<uint16_t>>& converted_host) {
    if (info.storage == weights::Storage::bf16) {
        slices.push_back(cuda::UploadSlice{
            info.mapped,
            info.file_offset,
            info.bytes,
            dst_dev,
            info.mapped ? nullptr : info.data,
        });
        return;
    }
    const std::vector<float> values = weights::read_tensor_f32(bundle, info);
    std::vector<uint16_t> bf16(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bf16[i] = f32_to_bf16(values[i]);
    converted_host.push_back(std::move(bf16));
    const std::vector<uint16_t>& owned = converted_host.back();
    slices.push_back(cuda::UploadSlice{
        nullptr,
        0,
        owned.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(owned.data()),
    });
}

void copy_small_host_pinned(void* dst_dev, const void* src_host, std::size_t bytes, Stream stream) {
    if (bytes == 0) return;
    std::optional<cuda::PinnedHost> stage = cuda::try_pin(bytes);
    if (stage) std::memcpy(stage->data(), src_host, bytes);
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage ? stage->data() : src_host, bytes,
                               cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
}

}  // namespace

Dspark::Dspark(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
               const std::filesystem::path& model_path, const SharedWeights& shared_weights,
               int max_ctx_tokens, Stream stream, bool emit_linear_tree,
               std::size_t vram_floor_bytes, const models::inkling2::ArchParams& arch)
    : arch_(arch),
      hidden_(arch.hidden),
      q_heads_(arch.q_heads),
      kv_heads_(arch.kv_heads),
      head_dim_(arch.head_dim),
      q_dim_(arch.q_dim()),
      kv_dim_(arch.kv_dim()),
      qkv_rows_(arch.q_dim() + 2 * arch.kv_dim()),
      window_(arch.window),
      local_slots_(arch.window + k_block),
      logits_stride_(arch.logits_stride),
      image_placeholder_id_(arch.image_placeholder_token_id),
      facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      emit_linear_tree_(emit_linear_tree),
      ctx_(max_ctx_tokens),
      max_tokens_(std::clamp(settings.max_tokens, 1, k_gamma)),
      shared_(shared_weights) {
    SEPPIA_CHECK(max_ctx_tokens >= 2 * k_block, "spec::dspark: max_ctx_tokens must be >= 16");
    SEPPIA_CHECK(shared_.embed.data != nullptr && shared_.embed_norm_dev != nullptr &&
                     shared_.unembed.data != nullptr,
                 "spec::dspark: missing shared target weights");
    SEPPIA_CHECK(shared_.embed.format == weights::QuantFormat::bf16 &&
                     shared_.embed.cols == hidden_,
                 "spec::dspark: shared embed must be BF16 [vocab, hidden]");
    SEPPIA_CHECK(shared_.unembed.cols == hidden_ &&
                     shared_.unembed.rows >= kd::k_candidates &&
                     shared_.unembed.rows <= logits_stride_,
                 "spec::dspark: shared unembed has invalid dimensions");

    vocab_ = (shared_.valid_vocab_size > 0) ? shared_.valid_vocab_size : shared_.unembed.rows;
    SEPPIA_CHECK(vocab_ >= kd::k_candidates && vocab_ <= shared_.unembed.rows &&
                     vocab_ <= logits_stride_,
                 "spec::dspark: invalid valid_vocab_size");
    context_rows_ = arch_.is_prod() ? k_context_rows : std::min(k_context_rows, 16);
    compact_vram_ = shared_.unembed.format != weights::QuantFormat::bf16 &&
                    shared_.unembed.format != weights::QuantFormat::fp8;
    if (arch_.is_prod()) {
        SEPPIA_CHECK(facts_.has_coop_launch,
                     "spec::dspark: cooperative launch required for markov_decode");
        markov_grid_ctas_ = kd::markov_decode_grid_ctas(facts_.sms);
        SEPPIA_CHECK(markov_grid_ctas_ >= 32,
                     "spec::dspark: insufficient SM occupancy for markov_decode");
    }
    paths_.l2_evict_first = facts_.has_l2_evict_first;
    paths_.pdl = facts_.has_pdl;
    enable_pdl_ = paths_.pdl;
    min_confidence_ = settings.min_confidence;
    min_confidence_explicit_ = settings.min_confidence_explicit;
    tree_opt_in_ = env::flag("SEPPIA_TREE_SPEC").value_or(false);

    const std::size_t kv_bytes_per_token = 4u * global_slot_bytes();
    const std::size_t usable_vram = cuda::available_vram_above_floor(-1, vram_floor_bytes);
    ctx_ = models::inkling2::plan_dspark_ctx_tokens(max_ctx_tokens, usable_vram,
                                                    kv_bytes_per_token, k_block);
    if (ctx_ < max_ctx_tokens) {
        perf::state().note("dspark_ctx_vram_clamped",
                           "inkling2::dspark: clamped DSpark KV ring to available VRAM headroom");
    }
    const std::size_t base_va = arch_.is_prod() ? k_heap_va_reserve_bytes : (std::size_t{64} << 20);
    const std::size_t need_va =
        static_cast<std::size_t>(ctx_) * kv_bytes_per_token * 2u +
        (arch_.is_prod() ? (std::size_t{1} << 30) : (std::size_t{32} << 20));
    if (cuda::vmm_supported()) heap_.reserve(std::max(base_va, need_va));
    activity_done_ = cuda::Event::create(cudaEventDisableTiming);
    const std::filesystem::path weights_file = resolve_weights_file(settings, model_path);
    load_weights(weights_file, stream);
    init_scratch_and_shortlist(settings.shortlist_path, stream);
    if (shared_.q8_workspace_dev == nullptr ||
        shared_.q8_workspace_bytes < kdense::q8_workspace_bytes()) {
        q8_workspace_owned_ = cuda::DeviceBuffer(kdense::q8_workspace_bytes());
        kdense::init_q8_workspace(q8_workspace_owned_.data(), q8_workspace_owned_.bytes(), stream);
        shared_.q8_workspace_dev = q8_workspace_owned_.data();
        shared_.q8_workspace_bytes = q8_workspace_owned_.bytes();
    }
    if (use_cuda_graphs_) {
        capture_graphs(stream);
    } else {
        reset(stream);
        cuda::sync_setup(stream);
    }
}

Dspark::~Dspark() noexcept {
    if (note_inflight_) cuda::drain_teardown(note_done_);
    if (activity_armed_ && activity_done_) {
        cuda::drain_teardown(activity_done_);
        activity_armed_ = false;
    }
}

void Dspark::load_weights(const std::filesystem::path& weights_file, Stream stream) {
    const weights::checkpoint::Bundle bundle(weights_file);
    cuda::Uploader uploader(std::size_t{16} << 20, 4);

    uint64_t fp = math::fnv1a64("seppia.draft.dspark.v2");
    fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::dspark));
    fp = math::hash_combine(fp, math::fnv1a64(os::path_utf8(weights_file.filename())));
    std::error_code fs_ec;
    fp = math::hash_combine(fp, static_cast<uint64_t>(std::filesystem::file_size(weights_file, fs_ec)));
    fp = math::hash_combine(fp, static_cast<uint64_t>(bundle.size()));
    for (std::string_view name : bundle.names()) {
        const weights::checkpoint::TensorInfo& t = bundle.require(name);
        fp = math::hash_combine(fp, math::fnv1a64(name));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.bytes));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.storage));
    }

    const weights::checkpoint::TensorInfo& gate0 = bundle.require("layers.0.mlp.gate_proj.weight");
    inter_ = static_cast<int>(tensor_rows(bundle, gate0));
    SEPPIA_CHECK(inter_ > 0 && tensor_cols(bundle, gate0) == hidden_,
                 "spec::dspark: invalid layers.0.mlp.gate_proj.weight shape");
    use_int4_ = arch_.is_prod() && (inter_ == 9216);

    const weights::checkpoint::TensorInfo& w1_probe = bundle.require("markov_head.markov_w1.weight");
    rank_ = static_cast<int>(tensor_cols(bundle, w1_probe));
    SEPPIA_CHECK(rank_ > 0 && rank_ <= kd::k_rank, "spec::dspark: invalid markov rank");
    rnn_in_ = 2 * rank_ + 2 * hidden_;
    rnn_out_ = 3 * rank_;

    const auto require_checked = [&](const std::string& name,
                                     const std::vector<int64_t>& shape) -> const weights::checkpoint::TensorInfo& {
        const weights::checkpoint::TensorInfo& t = bundle.require(name);
        SEPPIA_CHECK(shape_matches(bundle, t, shape), "spec::dspark: shape mismatch for " + name);
        return t;
    };

    auto shape_elems = [](const std::vector<int64_t>& shape) noexcept {
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        return n;
    };

    const auto persist_bf16 =
        [&](std::initializer_list<std::pair<std::string, std::vector<int64_t>>> parts) {
            std::size_t total_elems = 0;
            for (const auto& [name, shape] : parts) {
                (void)require_checked(name, shape);
                total_elems += shape_elems(shape);
            }
            auto* dst = static_cast<uint16_t*>(heap_.alloc(total_elems * sizeof(uint16_t)));
            std::vector<cuda::UploadSlice> slices;
            std::vector<std::vector<uint16_t>> converted;
            std::size_t elem_off = 0;
            for (const auto& [name, shape] : parts) {
                stage_bf16_upload(bundle, bundle.require(name), dst + elem_off, slices, converted);
                elem_off += shape_elems(shape);
            }
            uploader.upload(slices, stream);
            return dst;
        };

    {
        (void)require_checked("fuse_weight", {4, 4});
        const std::vector<float> fw = weights::read_tensor_f32(bundle, "fuse_weight");
        std::array<uint16_t, 16> alpha_host{};
        for (int r = 0; r < 4; ++r) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < 4; ++c) mx = std::max(mx, fw[std::size_t(r) * 4 + c]);
            float ex[4]{};
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                ex[c] = std::exp(fw[std::size_t(r) * 4 + c] - mx);
                sum += ex[c];
            }
            for (int c = 0; c < 4; ++c) {
                alpha_host[std::size_t(r) * 4 + c] = f32_to_bf16(ex[c] / sum);
            }
        }
        auto* d_alpha = static_cast<uint16_t*>(heap_.alloc(sizeof(alpha_host)));
        copy_small_host_pinned(d_alpha, alpha_host.data(), sizeof(alpha_host), stream);
        alpha_ = d_alpha;
    }

    const std::size_t cat_rows_bytes =
        std::size_t(2) * static_cast<std::size_t>(inter_) * static_cast<std::size_t>(hidden_) *
        sizeof(uint16_t);
    const std::size_t qkv_stage_bytes =
        std::size_t(3) * 2 * static_cast<std::size_t>(kv_dim_) * static_cast<std::size_t>(hidden_) *
        sizeof(uint16_t);
    cuda::DeviceBuffer cat(std::max(cat_rows_bytes, qkv_stage_bytes));

    const auto upload_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols) {
            int64_t rows = 0;
            std::vector<cuda::UploadSlice> slices;
            std::vector<std::vector<uint16_t>> converted;
            auto* base = static_cast<uint16_t*>(cat.data());
            for (const auto& [name, r] : parts) {
                const weights::checkpoint::TensorInfo& t = require_checked(name, {r, cols});
                stage_bf16_upload(bundle, t, base + std::size_t(rows) * static_cast<std::size_t>(cols),
                                  slices, converted);
                rows += r;
            }
            uploader.upload(slices, stream);
            return rows;
        };

    const auto quantize_fp8_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols) {
            const int64_t rows = upload_cat(parts, cols);
            auto* base = static_cast<uint16_t*>(cat.data());
            if (!arch_.is_prod()) {
                const std::size_t bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                    sizeof(uint16_t);
                void* d = heap_.alloc(bytes);
                CUDA_CHECK(cudaMemcpyAsync(d, base, bytes, cudaMemcpyDeviceToDevice, stream));
                return weights::Dense{
                    d, nullptr, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(cols), 0,
                    weights::QuantFormat::bf16,
                };
            }
            void* q = heap_.alloc(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
            auto* scales = static_cast<float*>(heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float)));
            kdense::quantize_fp8_rows(base, static_cast<int>(rows), static_cast<int>(cols), q, scales,
                                      stream);
            return weights::Dense{
                q, scales, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(cols), 0,
                weights::QuantFormat::fp8,
            };
        };

    const auto quantize_i4_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols) {
            const int64_t rows = upload_cat(parts, cols);
            auto* base = static_cast<uint16_t*>(cat.data());
            const std::size_t nib_bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
            const std::size_t scale_bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / kd::k_int4_group) *
                sizeof(uint16_t);
            void* nib = heap_.alloc(nib_bytes);
            auto* scales = static_cast<uint16_t*>(heap_.alloc(scale_bytes));
            kd::quantize_int4_g64(base, static_cast<int>(rows), static_cast<int>(cols), nib, scales,
                                  stream);
            return kd::Int4Matrix{nib, scales, static_cast<int>(rows), static_cast<int>(cols)};
        };

    {
        auto kv_name = [](int l, const char* x) {
            return "layers." + std::to_string(l) + ".self_attn." + x + "_proj_ctx.weight";
        };
        const std::vector<int64_t> kv_shape{kv_dim_, hidden_};
        if (!compact_vram_ && !use_int4_) {
            const uint16_t* all = persist_bf16({
                {kv_name(0, "k"), kv_shape},
                {kv_name(0, "v"), kv_shape},
                {kv_name(1, "k"), kv_shape},
                {kv_name(1, "v"), kv_shape},
                {kv_name(2, "k"), kv_shape},
                {kv_name(2, "v"), kv_shape},
            });
            for (int l = 0; l < kd::k_layers; ++l) {
                layers_[static_cast<std::size_t>(l)].wkv_ctx =
                    all + std::size_t(l) * 2 * static_cast<std::size_t>(kv_dim_) *
                              static_cast<std::size_t>(hidden_);
            }
        }
        const std::initializer_list<std::pair<std::string, int64_t>> kv_parts = {
            {kv_name(0, "k"), kv_dim_},
            {kv_name(0, "v"), kv_dim_},
            {kv_name(1, "k"), kv_dim_},
            {kv_name(1, "v"), kv_dim_},
            {kv_name(2, "k"), kv_dim_},
            {kv_name(2, "v"), kv_dim_},
        };
        if (use_int4_) {
            wkv_all_i4_ = quantize_i4_cat(kv_parts, hidden_);
        } else {
            wkv_all_ = quantize_fp8_cat(kv_parts, hidden_);
        }
    }

    for (int l = 0; l < kd::k_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        Layer& L = layers_[static_cast<std::size_t>(l)];
        L.in_norm = persist_bf16({{p + "input_layernorm.weight", {hidden_}}});
        L.post_norm = persist_bf16({{p + "post_attention_layernorm.weight", {hidden_}}});
        L.ctx_norm = persist_bf16({{p + "dflare_norm.weight", {hidden_}}});
        L.q_norm = persist_bf16({{a + "q_norm.weight", {head_dim_}}});
        L.k_norm = persist_bf16({{a + "k_norm.weight", {head_dim_}}});
        L.k_norm_ctx = persist_bf16({{a + "k_norm_ctx.weight", {head_dim_}}});
        const std::initializer_list<std::pair<std::string, int64_t>> qkv_parts = {
            {a + "q_proj.weight", q_dim_},
            {a + "k_proj.weight", kv_dim_},
            {a + "v_proj.weight", kv_dim_},
        };
        const std::initializer_list<std::pair<std::string, int64_t>> gu_parts = {
            {p + "mlp.gate_proj.weight", inter_},
            {p + "mlp.up_proj.weight", inter_},
        };
        if (use_int4_) {
            L.qkv_i4 = quantize_i4_cat(qkv_parts, hidden_);
            L.gate_up_i4 = quantize_i4_cat(gu_parts, hidden_);
            L.wo_i4 = quantize_i4_cat({{a + "o_proj.weight", hidden_}}, q_dim_);
            L.w_down_i4 = quantize_i4_cat({{p + "mlp.down_proj.weight", hidden_}}, inter_);
        } else {
            L.qkv = quantize_fp8_cat(qkv_parts, hidden_);
            L.gate_up = quantize_fp8_cat(gu_parts, hidden_);
            L.wo = quantize_fp8_cat({{a + "o_proj.weight", hidden_}}, q_dim_);
            L.w_down = quantize_fp8_cat({{p + "mlp.down_proj.weight", hidden_}}, inter_);
        }
    }

    final_norm_ = persist_bf16({{"norm.weight", {hidden_}}});
    mask_embed_ = persist_bf16({{"mask_embed", {hidden_}}});

    const std::string mh = "markov_head.";
    {
        const weights::checkpoint::TensorInfo& w1 = bundle.require(mh + "markov_w1.weight");
        SEPPIA_CHECK(weights::effective_tensor_shape(w1, 2).size() == 2 &&
                         tensor_cols(bundle, w1) == rank_ && tensor_rows(bundle, w1) >= vocab_,
                     "spec::dspark: invalid markov_w1.weight shape");
        const std::size_t w1_bytes =
            std::size_t(vocab_) * static_cast<std::size_t>(rank_) * sizeof(uint16_t);
        std::optional<cuda::MappedHost> mapped = cuda::try_map(w1_bytes);
        if (!mapped.has_value()) {
            throw std::runtime_error("spec::dspark: unable to map markov_w1 within host RAM budget");
        }
        w1_host_ = std::move(*mapped);
        if (w1.storage == weights::Storage::bf16) {
            if (w1.data != nullptr) {
                std::memcpy(w1_host_.data(), w1.data, w1_bytes);
            } else {
                bundle.read_bytes(w1.name, w1_host_.data(), w1_bytes);
            }
        } else {
            const std::vector<float> vals = weights::read_tensor_f32(bundle, w1);
            auto* dst = static_cast<uint16_t*>(w1_host_.data());
            const std::size_t n_elems = std::size_t(vocab_) * static_cast<std::size_t>(rank_);
            for (std::size_t i = 0; i < n_elems; ++i) dst[i] = f32_to_bf16(vals[i]);
        }
    }

    rnn_w_ = persist_bf16({{mh + "rnn_proj.weight", {rnn_out_, rnn_in_}}});
    rnn_b_ = persist_bf16({{mh + "rnn_proj.bias", {rnn_out_}}});
    f_norm_ = persist_bf16({{mh + "dflare_norm.weight", {hidden_}}});
    hw_ = persist_bf16({{mh + "hidden_out.weight", {hidden_, rank_}}});
    hb_ = persist_bf16({{mh + "hidden_out.bias", {hidden_}}});

    cuda::sync_setup(stream);

    fp = math::hash_combine(fp, static_cast<uint64_t>(ctx_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(inter_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(vocab_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(k_global_fp8 ? 1 : 0));
    fp = math::hash_combine(fp, static_cast<uint64_t>(use_int4_ ? 1 : 0));
    fp = math::hash_combine(fp, static_cast<uint64_t>(checkpoint_total_bytes()));
    fingerprint_hash_ = fp;
}

void Dspark::init_scratch_and_shortlist(const std::optional<std::filesystem::path>& shortlist_path,
                                        Stream stream) {
    auto alloc_bf16 = [&](std::size_t n) {
        return static_cast<uint16_t*>(heap_.alloc(n * sizeof(uint16_t)));
    };
    auto alloc_f32 = [&](std::size_t n) {
        return static_cast<float*>(heap_.alloc(n * sizeof(float)));
    };
    auto alloc_i32 = [&](std::size_t n) {
        return static_cast<int32_t*>(heap_.alloc(n * sizeof(int32_t)));
    };
    auto alloc_zero = [&](std::size_t bytes) {
        void* ptr = heap_.alloc(bytes);
        CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, stream));
        return ptr;
    };

    note_done_ = cuda::Event::create(cudaEventDisableTiming);
    note_stage_pinned_ = cuda::try_pin(k_note_stage_bytes);
    if (!note_stage_pinned_.has_value()) {
        note_stage_fallback_.resize(k_note_stage_bytes);
        perf::state().note("dspark_pageable_stage",
                           "host RAM tight; DSpark note_prompt staging fell back to pageable RAM");
    }
    add_scratch_.reserve(static_cast<std::size_t>(context_rows_));
    short_extra_.reserve(static_cast<std::size_t>(context_rows_));
    checkpoint_extra_.reserve(static_cast<std::size_t>(context_rows_));

    params_ = static_cast<kd::Params*>(alloc_zero(sizeof(kd::Params)));

    res_ = alloc_bf16(std::size_t(k_block) * static_cast<std::size_t>(hidden_));
    xn_ = alloc_bf16(std::size_t(k_block) * static_cast<std::size_t>(hidden_));
    q_ = alloc_bf16(std::size_t(k_block) * static_cast<std::size_t>(q_dim_));
    attn_o_ = alloc_bf16(std::size_t(k_block) * static_cast<std::size_t>(q_dim_));
    delta_ = alloc_f32(std::size_t(k_block) * static_cast<std::size_t>(hidden_));
    act_ = alloc_bf16(std::size_t(k_block) * static_cast<std::size_t>(inter_));
    f_rnn_ = alloc_bf16(static_cast<std::size_t>(hidden_));
    state_ = alloc_bf16(std::size_t(k_gamma + 1) * static_cast<std::size_t>(rank_));
    latent_ = alloc_bf16(static_cast<std::size_t>(rank_));
    qkv_out_ = alloc_f32(std::size_t(k_block) * static_cast<std::size_t>(qkv_rows_));
    if (!use_int4_) gu_out_ = alloc_f32(std::size_t(k_block) * 2 * static_cast<std::size_t>(inter_));

    topk_ws_ = alloc_zero(kd::topk_workspace_bytes(k_gamma));

    markov_bar_ = static_cast<uint32_t*>(alloc_zero(kd::k_markov_barrier_u32s * sizeof(uint32_t)));
    tree_prop_ = static_cast<kd::TreeProposal*>(heap_.alloc(sizeof(kd::TreeProposal)));
    tree_ws_ = heap_.alloc(kd::k_tree_ws_bytes);
    kd::TreeProposal init_tp{};
    for (int i = 0; i < k_block; ++i) {
        init_tp.mask[i] = (uint64_t{1} << (i + 1)) - 1ULL;
        init_tp.pos_delta[i] = static_cast<int8_t>(i);
        init_tp.parent[i] = static_cast<int8_t>(i - 1);
    }
    init_tp.reach_prob[0] = 1.0f;
    init_tp.selected_m = 2;
    init_tp.is_tree = 0;
    copy_small_host_pinned(tree_prop_, &init_tp, sizeof(init_tp), stream);
    CUDA_CHECK(cudaMemsetAsync(tree_ws_, 0, kd::k_tree_ws_bytes, stream));

    cand_val_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    cand_logits_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    part_ = alloc_f32(std::size_t(k_gamma) * static_cast<std::size_t>(rnn_out_));
    cand_idx_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    cand_row_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    prev_cand_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    picks_ = static_cast<uint64_t*>(heap_.alloc(std::size_t(k_gamma) * sizeof(uint64_t)));

    draft_logits_ = alloc_f32(std::size_t(k_gamma) * static_cast<std::size_t>(logits_stride_));
    conf_ = alloc_f32(k_gamma);
    qstats_ = alloc_f32(2 * k_gamma);
    tokens_ = alloc_i32(k_gamma);

    warm_taps_ = alloc_bf16(std::size_t(k_block) * 4 * static_cast<std::size_t>(hidden_));
    commit_xin_ = alloc_bf16(std::size_t(kd::k_layers) * k_block * static_cast<std::size_t>(hidden_));
    commit_kv_ = alloc_f32(std::size_t(k_block) * kd::k_layers * 2 * static_cast<std::size_t>(kv_dim_));

    const std::size_t attn_ws_bytes =
        arch_.is_prod() ? std::max(kd::attention_workspace_bytes(local_slots_),
                                   kd::attention_workspace_bytes(ctx_))
                        : std::size_t{256};
    const std::size_t ctx_c_bytes =
        math::align_up(std::size_t(k_commit_piece) * static_cast<std::size_t>(hidden_) *
                           sizeof(uint16_t),
                       256);
    const std::size_t ctx_kv_bytes =
        math::align_up(std::size_t(k_commit_piece) * 2 * static_cast<std::size_t>(kv_dim_) *
                           sizeof(uint16_t),
                       256);
    const std::size_t blas_bytes = math::align_up(k_blas_ws_bytes, 256);
    const bool need_wkv_tmp = compact_vram_ || use_int4_;
    const std::size_t wkv_tmp_bytes =
        need_wkv_tmp ? math::align_up(std::size_t(2) * static_cast<std::size_t>(kv_dim_) *
                                          static_cast<std::size_t>(hidden_) * sizeof(uint16_t),
                                      256)
                     : 0;
    const std::size_t commit_union_bytes = ctx_c_bytes + ctx_kv_bytes + blas_bytes + wkv_tmp_bytes;
    auto* shared_scratch =
        static_cast<std::byte*>(heap_.alloc(std::max(attn_ws_bytes, commit_union_bytes)));
    attn_ws_ = reinterpret_cast<float*>(shared_scratch);
    ctx_c_ = reinterpret_cast<uint16_t*>(shared_scratch);
    ctx_kv_ = reinterpret_cast<uint16_t*>(shared_scratch + ctx_c_bytes);
    blas_ws_ = shared_scratch + ctx_c_bytes + ctx_kv_bytes;
    if (need_wkv_tmp) {
        wkv_tmp_ = reinterpret_cast<uint16_t*>(shared_scratch + ctx_c_bytes + ctx_kv_bytes + blas_bytes);
    }

    CUDA_CHECK(cudaMemsetAsync(
        warm_taps_, 0, std::size_t(k_block) * 4 * static_cast<std::size_t>(hidden_) * sizeof(uint16_t),
        stream));
    CUDA_CHECK(cudaMemsetAsync(
        state_, 0, std::size_t(k_gamma + 1) * static_cast<std::size_t>(rank_) * sizeof(uint16_t),
        stream));
    CUDA_CHECK(cudaMemsetAsync(prev_cand_, 0, std::size_t(k_gamma) * kd::k_candidates * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(f_rnn_, 0, static_cast<std::size_t>(hidden_) * sizeof(uint16_t), stream));
    kd::fill_f32(draft_logits_, std::size_t(k_gamma) * static_cast<std::size_t>(logits_stride_),
                 -std::numeric_limits<float>::infinity(), stream);

    const auto make_segments = [&](std::initializer_list<int> rows_list) {
        std::vector<int> host;
        int begin = 0;
        int input = 0;
        for (int r : rows_list) {
            host.push_back(begin);
            host.push_back(begin + r);
            host.push_back(input++);
            begin += r;
        }
        int* d = alloc_i32(host.size());
        copy_small_host_pinned(d, host.data(), host.size() * sizeof(int), stream);
        return d;
    };

    if (!use_int4_) {
        seg_qkv_ = make_segments({qkv_rows_});
        seg_gate_up_ = make_segments({2 * inter_});
        seg_kv_ = make_segments({2 * kv_dim_, 2 * kv_dim_, 2 * kv_dim_});
    }

    short_in_.assign(static_cast<std::size_t>(vocab_), 0);
    int taken = 0;
    const int target_shortlist = std::min(k_shortlist_rows, vocab_);
    std::vector<uint32_t> custom_ranks;
    std::span<const uint32_t> ranks = k_shortlist_ranks;
    if (shortlist_path.has_value()) {
        const std::vector<std::byte> raw = os::read_file(*shortlist_path);
        if (raw.empty() || (raw.size() % sizeof(uint32_t)) != 0) {
            throw std::runtime_error(shortlist_path->string() +
                                     ": draft shortlist must be a non-empty uint32 binary");
        }
        custom_ranks.resize(raw.size() / sizeof(uint32_t));
        std::memcpy(custom_ranks.data(), raw.data(), raw.size());
        ranks = custom_ranks;
    }
    for (uint32_t tok : ranks) {
        if (taken >= target_shortlist) break;
        if (tok < static_cast<uint32_t>(vocab_) && !short_in_[tok]) {
            short_in_[tok] = 1;
            ++taken;
        }
    }
    if (shortlist_path.has_value() && taken == 0) {
        throw std::runtime_error(shortlist_path->string() +
                                 ": draft shortlist contained no valid token IDs");
    }
    for (int tok = 0; tok < vocab_ && taken < target_shortlist; ++tok) {
        if (!short_in_[static_cast<std::size_t>(tok)]) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            ++taken;
        }
    }
    for (int tok = k_special_token_begin; tok < vocab_; ++tok) {
        short_in_[static_cast<std::size_t>(tok)] = 1;
    }

    std::vector<int32_t> initial_ids;
    initial_ids.reserve(static_cast<std::size_t>(target_shortlist + 1024));
    for (int tok = 0; tok < vocab_; ++tok) {
        if (short_in_[static_cast<std::size_t>(tok)]) initial_ids.push_back(tok);
    }
    short_k_ = static_cast<int>(initial_ids.size());
    const int short_rows = static_cast<int>(
        math::align_up(static_cast<std::size_t>(short_k_ + context_rows_), 16));
    fingerprint_hash_ = math::hash_combine(fingerprint_hash_, static_cast<uint64_t>(short_k_));
    fingerprint_hash_ = math::hash_combine(
        fingerprint_hash_,
        math::fnv1a64(initial_ids.data(), initial_ids.size() * sizeof(int32_t)));

    base_ = alloc_f32(std::size_t(k_gamma) * short_rows);
    short_map_ = alloc_i32(static_cast<std::size_t>(short_rows));
    tok_to_row_ = alloc_i32(static_cast<std::size_t>(vocab_));
    w1_rows_ = alloc_bf16(std::size_t(short_rows) * static_cast<std::size_t>(rank_));
    fold_b_ = alloc_bf16(static_cast<std::size_t>(short_rows));
    if (!arch_.is_prod()) {
        short_w_bf16_ = alloc_bf16(std::size_t(short_rows) * static_cast<std::size_t>(hidden_));
        CUDA_CHECK(cudaMemsetAsync(
            short_w_bf16_, 0,
            std::size_t(short_rows) * static_cast<std::size_t>(hidden_) * sizeof(uint16_t),
            stream));
    }
    const bool fold_bf16 = !arch_.is_prod() ||
                           shared_.unembed.format == weights::QuantFormat::bf16 ||
                           shared_.unembed.format == weights::QuantFormat::fp8;
    if (fold_bf16) {
        fold_w_ = heap_.alloc(std::size_t(short_rows) * static_cast<std::size_t>(rank_) *
                              sizeof(uint16_t));
    } else {
        fold_w_ = heap_.alloc(std::size_t(short_rows) * static_cast<std::size_t>(rank_));
        fold_s_ = alloc_f32(static_cast<std::size_t>(short_rows));
    }

    if (use_int4_) {
        const std::size_t nib_bytes = std::size_t(short_rows) * (hidden_ / 2);
        const std::size_t sc_bytes =
            std::size_t(short_rows) * (hidden_ / kd::k_int4_group) * sizeof(uint16_t);
        short_i4_.nibbles = heap_.alloc(nib_bytes);
        short_i4_.scales_f16 = static_cast<uint16_t*>(heap_.alloc(sc_bytes));
        short_i4_.rows = short_rows;
        short_i4_.cols = hidden_;
        CUDA_CHECK(cudaMemsetAsync(short_i4_.nibbles, 0, nib_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(short_i4_.scales_f16, 0, sc_bytes, stream));
    }
    CUDA_CHECK(cudaMemsetAsync(short_map_, 0, std::size_t(short_rows) * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(tok_to_row_, 0xff, std::size_t(vocab_) * sizeof(int32_t), stream));
    seg_short_ = make_segments({short_k_});
    upload_w1_and_map(initial_ids, 0, short_k_, stream);

    short_head_ = shared_.unembed;
    short_head_.rows = short_rows;
    short_head_.row_map = short_map_;
    kd::fill_f32(base_, std::size_t(k_gamma) * short_rows, -std::numeric_limits<float>::infinity(),
                 stream);

    for (int l = 0; l < kd::k_layers; ++l) {
        Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        const std::size_t kv_bytes =
            local ? std::size_t(local_slots_) * static_cast<std::size_t>(kv_dim_) * sizeof(uint16_t)
                  : std::size_t(ctx_) * global_slot_bytes();
        L.k_ctx = heap_.alloc(kv_bytes);
        L.v_ctx = heap_.alloc(kv_bytes);
        CUDA_CHECK(cudaMemsetAsync(L.k_ctx, 0, kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(L.v_ctx, 0, kv_bytes, stream));
        L.ctx_pos = local ? alloc_i32(window_) : nullptr;
        if (L.ctx_pos != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(L.ctx_pos, 0xff,
                                       static_cast<std::size_t>(window_) * sizeof(int32_t),
                                       stream));
        }
        ctx_layers_.ctx_norm_bf16[l] = L.ctx_norm;
        ctx_layers_.k_norm_ctx_bf16[l] = L.k_norm_ctx;
        ctx_layers_.k_cache[l] = L.k_ctx;
        ctx_layers_.v_cache[l] = L.v_ctx;
        ctx_layers_.is_fp8[l] = !local && k_global_fp8;
        ctx_layers_.ctx_pos[l] = L.ctx_pos;
        ctx_layers_.ring_slots[l] = local ? window_ : ctx_;
    }

    const std::size_t ckpt_bytes = checkpoint_total_bytes();
    checkpoint_host_ = cuda::try_map(ckpt_bytes);
    if (checkpoint_host_.has_value()) {
        std::memset(checkpoint_host_->data(), 0, ckpt_bytes);
        checkpoint_buf_ = static_cast<std::byte*>(checkpoint_host_->device_ptr());
    } else {
        perf::state().note("dspark_vram_checkpoint",
                           "host RAM tight; DSpark checkpoint buffer placed in VRAM");
        checkpoint_buf_ = static_cast<std::byte*>(heap_.alloc(ckpt_bytes));
        CUDA_CHECK(cudaMemsetAsync(checkpoint_buf_, 0, ckpt_bytes, stream));
    }
}

void Dspark::capture_graphs(Stream stream) {
    std::vector<int> buckets;
    for (int b = 256; b < ctx_; b *= 2) buckets.push_back(b);
    buckets.push_back(ctx_);

    kd::set_inputs(params_, 0, 0, 0.0f, stream);
    kd::set_commit(params_, warm_taps_, k_block, 0, stream);
    for (int b : buckets) {
        run_draft(b, false, stream);
        run_draft(b, true, stream);
    }
    run_small_commit(stream);
    cuda::sync_setup(stream);

    bucket_graphs_.clear();
    bucket_graphs_.reserve(buckets.size());
    for (int b : buckets) {
        BucketGraphs bg{};
        bg.bucket = b;
        const auto emit_draft = [&] { run_draft(b, false, stream); };
        bg.draft.capture(stream, emit_draft);
        bg.draft.instantiate(stream);
        const auto emit_tree = [&] { run_draft(b, true, stream); };
        bg.draft_tree.capture(stream, emit_tree);
        bg.draft_tree.instantiate(stream);
        bucket_graphs_.push_back(std::move(bg));
    }
    const auto emit_commit = [&] { run_small_commit(stream); };
    commit_graph_.capture(stream, emit_commit);
    commit_graph_.instantiate(stream);

    reset(stream);
    cuda::sync_setup(stream);
}

Proposal Dspark::proposal_buffers() const noexcept { return make_proposal(); }

Proposal Dspark::make_proposal() const noexcept {
    return Proposal{
        .mode = Mode::distribution,
        .tokens_dev = tokens_,
        .logits_dev = draft_logits_,
        .confidences_dev = conf_,
        .count_dev = nullptr,
        .logits_stride_elems = logits_stride_,
        .max_tokens = max_tokens_,
        .host_count = -1,
    };
}


}  // namespace seppia::models::inkling2
