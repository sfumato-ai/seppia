#include "models/qwen35/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/common/footprint.h"
#include "models/common/vision/layout.h"
#include "models/common/reclaim.h"
#include "models/common/weight_layout.h"
#include "nn/moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;
constexpr uint32_t k_qwen35_state_magic = 0x51573335u;
constexpr uint32_t k_qwen35_state_schema_version = 1u;
constexpr std::size_t k_qwen35_slot_meta_words = 4u;

int try_resolve_phys_slot(const model::KvSlots& slots, SlotRef ref) noexcept {
    if (ref.kind == SlotKind::active) {
        return (ref.id >= 0 && ref.id < slots.max_slots) ? ref.id : -1;
    }
    if (ref.id < 0 || ref.id >= slots.checkpoint_slots) return -1;
    const int phys = slots.max_slots + ref.id;
    return phys < k_max_total_slots ? phys : -1;
}

}  // namespace

model::ElasticKvArgs Model::elastic_kv_args(bool invalidate_graphs) {
    const bool is_wddm = cfg_.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg_.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{vram::steady_floor_bytes(is_wddm, cfg_.facts.vram_bytes)};
    return model::ElasticKvArgs{
        .moe_cache = &weights_->moe_cache,
        .spill_moe = weights_->spill_moe.get(),
        .model = invalidate_graphs ? this : nullptr,
        .drafter = drafter_,
        .stream = stream_.get(),
        .aux_sync_streams = aux_sync_streams_,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .is_wddm = is_wddm,
        .log_prefix = "qwen35",
    };
}

void Model::drain_prefill_tok_ring() {
    for (std::size_t i = 0; i < ev_prefill_tok_done_.size(); ++i) {
        if (prefill_tok_in_flight_[i] && ev_prefill_tok_done_[i]) {
            cuda::sync_stage(ev_prefill_tok_done_[i]);
            prefill_tok_in_flight_[i] = false;
        }
    }
    if (prefill_embed_in_flight_ && ev_prefill_embed_done_) {
        cuda::sync_stage(ev_prefill_embed_done_);
        prefill_embed_in_flight_ = false;
    }
    prefill_tok_ring_slot_ = 0;
}

std::size_t Model::kv_page_bytes_total() const noexcept {
    const KvPlaneBytes pb = layer_kv_bytes(kv_.format, kernels::attn::k_kv_page_tokens, model_);
    return static_cast<std::size_t>(num_full_) * pb.total();
}

std::size_t Model::measure_slot_state_bytes() const noexcept {
    return estimate_slot_state_bytes(model_, kv_.format, slots_.max_pages_per_slot) +
           models::Sampler::per_slot_state_bytes(model_.vocab_size);
}

std::size_t Model::measure_spec_verify_row_bytes() const noexcept {
    return estimate_spec_verify_row_bytes(model_, kv_.format, num_taps_) +
           models::Sampler::per_verify_row_bytes(model_.vocab_size);
}

BatchSpec Model::batch_spec() const noexcept {
    BatchSpec s{};
    const bool has_rec = num_gdn_ > 0 || kv::is_sealed(kv_.format);
    s.branch_mode = has_rec ? BranchMode::checkpointed : BranchMode::any_page;
    s.page_tokens = kernels::attn::k_kv_page_tokens;
    s.min_prefix_align_tokens = kernels::attn::k_kv_page_tokens;
    s.max_slots = batch_pool_initialized_ ? slots_.max_slots : k_max_active_slots;
    s.recommended_max_slots = 32;
    s.max_kv_pages = kv_.max_pages;
    s.mapped_kv_pages = kv_.mapped_pages;
    s.checkpoint_slots = batch_pool_initialized_ ? slots_.checkpoint_slots
                                                 : (has_rec ? k_max_checkpoint_slots : 0);
    s.kv_page_bytes = kv_page_bytes_total();
    s.slot_state_bytes = measure_slot_state_bytes();
    const std::size_t sampler_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, slots_.max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes =
        s.slot_state_bytes > (sampler_b + bt_b) ? (s.slot_state_bytes - sampler_b - bt_b) : 0;
    s.max_neural_spec_slots =
        (drafter_ != nullptr) ? std::min(s.max_slots, drafter_->slot_caps().max_neural_slots) : 0;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        batch_pool_initialized_ ? fitted_spec_verify_rows_ : k_max_spec_verify_rows;
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        s.max_neural_spec_slots = std::min(s.max_neural_spec_slots, s.max_slots);
    }
    s.spec_verify_row_bytes = measure_spec_verify_row_bytes();
    if (batch_pool_initialized_ && slots_.max_slots >= 2 && dev_block_tables_ != nullptr &&
        dev_batch_logits_ != nullptr && host_prefill_tokens_[0] != nullptr &&
        host_prefill_tokens_[1] != nullptr) {
        s.packed_prefill_cap_tokens = std::min(prefill_chunk_cap(), prefill_tok_cap_);
    }
    s.has_offloaded_experts =
        (weights_ != nullptr &&
         (cfg_.memory_plan.has_spilled_experts || weights_->moe_cache.is_degraded() ||
          (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0)));
    s.supports_device_drafts = (weights_ != nullptr && !weights_->embed_on_host);
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int gdn_ck = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    s.supports_batch_trees =
        s.supports_device_drafts && (num_gdn_ == 0 || (gdn_hd == 128 && gdn_ck == 4));
    return s;
}

std::size_t Model::pruned_unembed_reserve_bytes() const noexcept {
    if (!cfg_.use_pruned_unembed || pruned_head_.ready || weights_ == nullptr ||
        !lm_head_.supports_pruned()) {
        return 0;
    }
    return pruned_head_.reserve_bytes(weights_->lm_head, model_.vocab_size);
}

std::size_t Model::measure_fixed_overhead_bytes() const noexcept {
    const int base_rows = cfg_.enable_spec ? k_max_decode_m : 1;
    const FixedArenaLayout layout =
        plan_fixed_arena(model_, cfg_.facts, cfg_.profile.precision.paths,
                         weights_ != nullptr && weights_->embed_on_host, base_rows, 0, 0, false,
                         sizeof(StepInDev), sizeof(StepOutDev));
    const std::size_t sampler_single_logits =
        math::align_up(static_cast<std::size_t>(std::max(0, model_.vocab_size)) * sizeof(float),
                       k_align);
    return vram::sat_add(layout.total_bytes, sampler_single_logits);
}

void Model::allocate_gdn_stash(int max_rows) {
    max_rows = std::max(max_rows, k_max_decode_m);
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const bool sealed = kv::is_sealed(kv_.format);

    Bump sb = Bump::measure();
    std::array<std::vector<std::size_t>, 2> qkv_off{};
    std::array<std::vector<std::size_t>, 2> cin_off{};
    std::array<std::vector<std::size_t>, 2> a_off{};
    std::array<std::vector<std::size_t>, 2> b_off{};
    const std::size_t qkv_b = static_cast<std::size_t>(max_rows) *
                              static_cast<std::size_t>(qkv_dim) * sizeof(__nv_bfloat16);
    const std::size_t ab_b = static_cast<std::size_t>(max_rows) *
                             static_cast<std::size_t>(v_heads) * sizeof(__nv_bfloat16);
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        qkv_off[bu].resize(static_cast<std::size_t>(num_gdn_));
        cin_off[bu].resize(static_cast<std::size_t>(num_gdn_));
        a_off[bu].resize(static_cast<std::size_t>(num_gdn_));
        b_off[bu].resize(static_cast<std::size_t>(num_gdn_));
        for (int g = 0; g < num_gdn_; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            qkv_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            cin_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            a_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
            b_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
        }
    }
    const std::size_t desc_b =
        static_cast<std::size_t>(std::max(1, num_gdn_)) * sizeof(kernels::gdn::CommitLayerArgs);
    const std::size_t desc_off0 = model::bump_offset(sb, desc_b, k_align);
    const std::size_t desc_off1 = model::bump_offset(sb, desc_b, k_align);

    gdn_stash_arena_.resize(sb.used_bytes(k_align), stream_.get());
    auto* base = static_cast<std::byte*>(gdn_stash_arena_.data());
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        gdn_qkv_conv_stash_[bu].resize(static_cast<std::size_t>(num_gdn_));
        gdn_conv_in_stash_[bu].resize(static_cast<std::size_t>(num_gdn_));
        gdn_a_stash_[bu].resize(static_cast<std::size_t>(num_gdn_));
        gdn_b_stash_[bu].resize(static_cast<std::size_t>(num_gdn_));
        for (int g = 0; g < num_gdn_; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            gdn_qkv_conv_stash_[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + qkv_off[bu][gi]);
            gdn_conv_in_stash_[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + cin_off[bu][gi]);
            gdn_a_stash_[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + a_off[bu][gi]);
            gdn_b_stash_[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + b_off[bu][gi]);
        }
    }
    dev_gdn_commit_descs_[0] = reinterpret_cast<kernels::gdn::CommitLayerArgs*>(base + desc_off0);
    dev_gdn_commit_descs_[1] = reinterpret_cast<kernels::gdn::CommitLayerArgs*>(base + desc_off1);
    gdn_stash_max_rows_ = max_rows;

    seal_kv_stash_.assign(static_cast<std::size_t>(num_full_), nullptr);
    if (sealed && num_full_ > 0) {
        const std::size_t row_b = 2u * static_cast<std::size_t>(model_.kv_heads) *
                                  static_cast<std::size_t>(model_.head_dim) * sizeof(uint16_t);
        const std::size_t layer_b =
            math::align_up(static_cast<std::size_t>(max_rows) * row_b, k_align);
        seal_stash_arena_.resize(static_cast<std::size_t>(num_full_) * layer_b, stream_.get());
        auto* sbase = static_cast<std::byte*>(seal_stash_arena_.data());
        for (int f = 0; f < num_full_; ++f) {
            seal_kv_stash_[static_cast<std::size_t>(f)] =
                sbase + static_cast<std::size_t>(f) * layer_b;
        }
    } else {
        seal_stash_arena_ = cuda::Arena{};
    }
    upload_gdn_commit_descs(stream_.get());
}

void Model::upload_gdn_commit_descs(Stream stream) {
    if (num_gdn_ <= 0 || dev_gdn_commit_descs_[0] == nullptr) return;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int full_iv = effective_full_interval(model_);

    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        std::vector<kernels::gdn::CommitLayerArgs> descs(static_cast<std::size_t>(num_gdn_));
        for (int il = 0; il < model_.num_layers; ++il) {
            if (is_full_layer(il, full_iv)) continue;
            const int g = gdn_layer_slot(il, full_iv);
            const auto gi = static_cast<std::size_t>(g);
            const GdnWeights& gw = weights_->layers[static_cast<std::size_t>(il)].gdn;
            descs[gi] = kernels::gdn::CommitLayerArgs{
                .qkv_conv = gdn_qkv_conv_stash_[bu][gi],
                .conv_in = gdn_conv_in_stash_[bu][gi],
                .a = gdn_a_stash_[bu][gi],
                .b = gdn_b_stash_[bu][gi],
                .a_log = gw.a_log,
                .dt_bias = gw.dt_bias,
                .conv_state = gdn_conv_[bu][gi],
                .rec_state = gdn_rec_[gi],
                .qkv_stride = qkv_dim,
                .ba_stride = v_heads,
                .a_is_neg_exp = gw.a_is_neg_exp,
                .conv_slot_stride_elems = gdn_conv_slot_stride_elems_,
                .rec_slot_stride_elems = gdn_rec_slot_stride_elems_,
            };
            gdn_head_map_ = gw.head_map;
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_gdn_commit_descs_[bu], descs.data(),
                                   descs.size() * sizeof(kernels::gdn::CommitLayerArgs),
                                   cudaMemcpyHostToDevice, stream));
    }
    cuda::sync_setup(stream);
}

spec::GqaCommitTarget Model::gqa_commit_target() const noexcept {
    return spec::GqaCommitTarget{
        .format = kv_.format,
        .num_full_layers = num_full_,
        .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
        .kv_k = kv_.k_ptrs.data(),
        .kv_v = kv_.v_ptrs.data(),
        .kv_aux = kv_.aux_ptrs.data(),
        .kv_k_sink = kv_.k_sink_ptrs.data(),
        .kv_v_sink = kv_.v_sink_ptrs.data(),
        .kv_k_win = kv_.k_win_ptrs.data(),
        .kv_v_win = kv_.v_win_ptrs.data(),
        .seal_kv_stash = kv::is_sealed(kv_.format) ? seal_kv_stash_.data() : nullptr,
        .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
        .sink_slot_stride_bytes = static_cast<int64_t>(kv_.sink_slot_stride_bytes),
        .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
    };
}

void Model::flush_pending_gdn_if_needed(Stream stream) {
    if (!pending_gdn_.has_pending() || num_gdn_ <= 0) {
        pending_gdn_.reset();
        return;
    }
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    pending_gdn_.flush(
        stream,
        [&](const spec::PendingSoloUpload& up) {
            const auto bu = static_cast<std::size_t>(up.bank & 1);
            if (dev_gdn_commit_descs_[bu] == nullptr) return;
            const auto shape = make_gdn_shape(model_, static_cast<std::size_t>(num_gdn_),
                                              cfg_.facts.l2_bytes, gdn_head_map_, 1, l2_persist_on);
            kernels::gdn::commit_all_layers(shape, dev_gdn_commit_descs_[bu], num_gdn_,
                                            up.commit_dev, 0, stream);
            if ((up.bank & 1) == 1) {
                for (int g = 0; g < num_gdn_; ++g) {
                    const auto gi = static_cast<std::size_t>(g);
                    CUDA_CHECK(cudaMemcpyAsync(gdn_conv_[0][gi], gdn_conv_[1][gi], conv_b,
                                               cudaMemcpyDeviceToDevice, stream));
                }
            }
        },
        [&](const spec::PendingBatchUpload& up) {
            const auto bu = static_cast<std::size_t>(up.bank & 1);
            if (dev_gdn_commit_descs_[bu] == nullptr) return;
            const auto shape = make_gdn_shape(model_, static_cast<std::size_t>(num_gdn_),
                                              cfg_.facts.l2_bytes, gdn_head_map_,
                                              std::max(1, up.active_count), l2_persist_on);
            kernels::gdn::commit_all_layers_slots(shape, dev_gdn_commit_descs_[bu], num_gdn_,
                                                  up.slots_dev, up.accepted_dev, up.bucket_slots,
                                                  stream, up.commits_dev);
            if ((up.bank & 1) == 1) {
                for (int b = 0; b < up.bucket_slots; ++b) {
                    const int32_t slot_id = up.host_slots[static_cast<std::size_t>(b)].slot_id;
                    if (slot_id < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(slot_id) *
                        static_cast<std::size_t>(gdn_conv_slot_stride_elems_);
                    for (int g = 0; g < num_gdn_; ++g) {
                        const auto gi = static_cast<std::size_t>(g);
                        CUDA_CHECK(cudaMemcpyAsync(gdn_conv_[0][gi] + off, gdn_conv_[1][gi] + off,
                                                   conv_b, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
        });
    if (dev_step_in_ != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(dev_step_in_->prev_slot_accepted, 0,
                                   sizeof(dev_step_in_->prev_slot_accepted), stream));
        CUDA_CHECK(cudaMemsetAsync(dev_step_in_->prev_slot_commits, 0,
                                   sizeof(dev_step_in_->prev_slot_commits), stream));
        CUDA_CHECK(cudaMemsetAsync(&dev_step_in_->prev_tree_commit, 0,
                                   sizeof(dev_step_in_->prev_tree_commit), stream));
        CUDA_CHECK(cudaMemsetAsync(&dev_step_in_->cur_gdn_bank, 0, sizeof(int32_t), stream));
    }
}

void Model::reset_gdn_slot(int32_t slot_id, Stream stream) {
    if (num_gdn_ <= 0) return;
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);
    for (int g = 0; g < num_gdn_; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        for (int bank = 0; bank < 2; ++bank) {
            float* cp = gdn_conv_[static_cast<std::size_t>(bank)][gi] +
                        static_cast<std::size_t>(slot_id) * gdn_conv_slot_stride_elems_;
            CUDA_CHECK(cudaMemsetAsync(cp, 0, conv_b, stream));
        }
        float* rp = gdn_rec_[gi] + static_cast<std::size_t>(slot_id) * gdn_rec_slot_stride_elems_;
        CUDA_CHECK(cudaMemsetAsync(rp, 0, rec_b, stream));
    }
}

void Model::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "qwen35::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1,
                 "qwen35::init_batch_pool: reserved_kv_pages must be >= 1");

    clear_all_graphs();
    Stream stream = stream_.get();
    pending_gdn_.init(cfg.max_slots, stream);
    pending_gdn_.reset();
    (void)pruned_head_.try_init(cfg_.use_pruned_unembed, weights_->lm_head, model_.vocab_size,
                                cfg_.facts, stream, cfg_.vram_floor_bytes,
                                "qwen35: pruned unembed skipped (VRAM headroom)");

    const int page_tokens = kernels::attn::k_kv_page_tokens;
    const ElasticCtxBounds bounds = resolve_elastic_ctx_bounds(cfg, page_tokens);
    const int reserved_pages = bounds.reserved_kv_pages;
    const int initial_pages = bounds.initial_kv_pages;
    const int max_ctx = bounds.reserved_ctx_tokens;

    const int checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    total_slots_ = cfg.max_slots + checkpoint_slots;
    kv_vmm_ = cfg_.kv_grow && cuda::vmm_supported();

    const KvPlaneBytes page_b = layer_kv_bytes(kv_.format, page_tokens, model_);
    kv_.page_tokens = page_tokens;
    kv_.num_layers = num_full_;
    kv_.max_ctx = max_ctx;
    kv_.init_mapped_pages = std::max(1, initial_pages);
    kv_.init_mapped_ctx = std::min(max_ctx, kv_.init_mapped_pages * page_tokens);
    kv_.max_pages = reserved_pages;
    kv_.mapped_pages = 0;
    kv_.mapped_ctx = 0;
    ++kv_.generation;
    kv_.k_page_bytes = page_b.k;
    kv_.v_page_bytes = page_b.v;
    kv_.aux_page_bytes = page_b.aux;

    const std::size_t res_k = static_cast<std::size_t>(reserved_pages) * page_b.k;
    const std::size_t res_v = static_cast<std::size_t>(reserved_pages) * page_b.v;
    const std::size_t res_a = static_cast<std::size_t>(reserved_pages) * page_b.aux;

    const auto nf = static_cast<std::size_t>(num_full_);
    kv_.k_ptrs.assign(nf, nullptr);
    kv_.v_ptrs.assign(nf, nullptr);
    kv_.aux_ptrs.assign(nf, nullptr);
    kv_.k_heaps.clear();
    kv_.v_heaps.clear();
    kv_.aux_heaps.clear();
    kv_arena_.resize(0, stream);

    if (kv_vmm_ && nf > 0) {
        kv_.k_heaps.resize(nf);
        kv_.v_heaps.resize(nf);
        if (res_a > 0) kv_.aux_heaps.resize(nf);
        for (std::size_t f = 0; f < nf; ++f) {
            kv_.k_heaps[f].reserve(res_k);
            kv_.k_ptrs[f] = kv_.k_heaps[f].base();
            kv_.v_heaps[f].reserve(res_v);
            kv_.v_ptrs[f] = kv_.v_heaps[f].base();
            if (res_a > 0) {
                kv_.aux_heaps[f].reserve(res_a);
                kv_.aux_ptrs[f] = kv_.aux_heaps[f].base();
            }
        }
        (void)kv_.grow_pages(initial_pages, 0, elastic_kv_args(false));
    } else if (nf > 0) {
        Bump kb = Bump::measure();
        std::vector<std::size_t> k_off(nf), v_off(nf), a_off(nf, 0);
        for (std::size_t f = 0; f < nf; ++f) {
            k_off[f] = model::bump_offset(kb, res_k, k_align);
            v_off[f] = model::bump_offset(kb, res_v, k_align);
            if (res_a > 0) a_off[f] = model::bump_offset(kb, res_a, k_align);
        }
        kv_arena_.resize(kb.used_bytes(k_align), stream);
        CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_arena_.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(kv_arena_.data());
        for (std::size_t f = 0; f < nf; ++f) {
            kv_.k_ptrs[f] = base + k_off[f];
            kv_.v_ptrs[f] = base + v_off[f];
            if (res_a > 0) kv_.aux_ptrs[f] = base + a_off[f];
        }
        kv_.mapped_pages = reserved_pages;
        kv_.mapped_ctx = max_ctx;
    } else {
        kv_.mapped_pages = initial_pages;
        kv_.mapped_ctx = std::min(max_ctx, initial_pages * page_tokens);
    }

    const bool sealed = kv::is_sealed(kv_.format);
    kv_.k_sink_ptrs.assign(nf, nullptr);
    kv_.v_sink_ptrs.assign(nf, nullptr);
    kv_.k_win_ptrs.assign(nf, nullptr);
    kv_.v_win_ptrs.assign(nf, nullptr);
    if (sealed && nf > 0) {
        const std::size_t sink_b = math::align_up(kv::seal_sink_visit_bytes(model_), k_align);
        const std::size_t win_b = math::align_up(kv::seal_win_visit_bytes(model_), k_align);
        kv_.sink_slot_stride_bytes = sink_b;
        kv_.win_slot_stride_bytes = win_b;
        const std::size_t slots_u = static_cast<std::size_t>(total_slots_);
        Bump sb = Bump::measure();
        std::vector<std::size_t> ks_off(nf), vs_off(nf), kw_off(nf), vw_off(nf);
        for (std::size_t f = 0; f < nf; ++f) {
            ks_off[f] = model::bump_offset(sb, slots_u * sink_b, k_align);
            vs_off[f] = model::bump_offset(sb, slots_u * sink_b, k_align);
            kw_off[f] = model::bump_offset(sb, slots_u * win_b, k_align);
            vw_off[f] = model::bump_offset(sb, slots_u * win_b, k_align);
        }
        seal_arena_.resize(sb.used_bytes(k_align), stream);
        CUDA_CHECK(cudaMemsetAsync(seal_arena_.data(), 0, seal_arena_.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(seal_arena_.data());
        for (std::size_t f = 0; f < nf; ++f) {
            kv_.k_sink_ptrs[f] = base + ks_off[f];
            kv_.v_sink_ptrs[f] = base + vs_off[f];
            kv_.k_win_ptrs[f] = base + kw_off[f];
            kv_.v_win_ptrs[f] = base + vw_off[f];
        }
    } else {
        seal_arena_ = cuda::Arena{};
        kv_.sink_slot_stride_bytes = 0;
        kv_.win_slot_stride_bytes = 0;
    }

    const auto ng = static_cast<std::size_t>(num_gdn_);
    const std::size_t conv_stride = math::align_up(gdn_conv_elems(model_), std::size_t{64});
    const std::size_t rec_layer_stride = math::align_up(gdn_rec_elems(model_), std::size_t{64});
    gdn_conv_slot_stride_elems_ = static_cast<int64_t>(conv_stride);
    gdn_rec_layer_stride_elems_ = static_cast<int64_t>(rec_layer_stride);
    gdn_rec_slot_stride_elems_ = static_cast<int64_t>(ng * rec_layer_stride);
    gdn_rec_base_ = nullptr;
    cuda::clear_l2_access_window(stream);
    if (aux_stream_) cuda::clear_l2_access_window(aux_stream_.get());
    l2_persist_.reset();
    if (ng > 0) {
        const std::size_t slots_u = static_cast<std::size_t>(total_slots_);
        Bump gb = Bump::measure();
        std::array<std::vector<std::size_t>, 2> c_off{};
        for (int bank = 0; bank < 2; ++bank) {
            c_off[static_cast<std::size_t>(bank)].resize(ng);
            for (std::size_t g = 0; g < ng; ++g) {
                c_off[static_cast<std::size_t>(bank)][g] =
                    model::bump_offset(gb, slots_u * conv_stride * sizeof(float), k_align);
            }
        }
        const std::size_t rec_total_b =
            slots_u * static_cast<std::size_t>(gdn_rec_slot_stride_elems_) * sizeof(float);
        const std::size_t rec_base_off =
            rec_total_b > 0 ? model::bump_offset(gb, rec_total_b, k_align) : 0;
        gdn_arena_.resize(gb.used_bytes(k_align), stream);
        CUDA_CHECK(cudaMemsetAsync(gdn_arena_.data(), 0, gdn_arena_.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(gdn_arena_.data());
        for (int bank = 0; bank < 2; ++bank) {
            const auto bu = static_cast<std::size_t>(bank);
            gdn_conv_[bu].resize(ng);
            for (std::size_t g = 0; g < ng; ++g) {
                gdn_conv_[bu][g] = reinterpret_cast<float*>(base + c_off[bu][g]);
            }
        }
        gdn_rec_base_ =
            rec_total_b > 0 ? reinterpret_cast<float*>(base + rec_base_off) : nullptr;
        gdn_rec_.resize(ng);
        for (std::size_t g = 0; g < ng; ++g) {
            gdn_rec_[g] =
                gdn_rec_base_ + g * static_cast<std::size_t>(gdn_rec_layer_stride_elems_);
        }

        const std::size_t per_slot_rec_bytes =
            static_cast<std::size_t>(gdn_rec_slot_stride_elems_) * sizeof(float);
        const std::size_t per_slot_gdn_bytes =
            per_slot_rec_bytes +
            ng * static_cast<std::size_t>(gdn_conv_slot_stride_elems_) * sizeof(float);
        l2_persist_.configure(
            l2::PersistBudget{
                .enabled =
                    cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state,
                .l2_bytes = cfg_.facts.l2_bytes,
                .persisting_l2_max_bytes = cfg_.facts.persisting_l2_max_bytes,
                .access_policy_max_window_bytes = cfg_.facts.access_policy_max_window_bytes,
            },
            gdn_rec_base_, per_slot_rec_bytes, per_slot_gdn_bytes, stream,
            aux_stream_ ? aux_stream_.get() : nullptr);
    }

    const int max_verify_rows = std::clamp(
        std::max({cfg.max_spec_verify_rows, cfg.max_slots, k_max_decode_m}), k_max_decode_m,
        k_max_step_rows);
    fitted_spec_verify_rows_ = max_verify_rows;
    batch_logits_rows_ = static_cast<int>(step_row_bucket_for(max_verify_rows));

    const FixedArenaLayout fl =
        plan_fixed_arena(model_, cfg_.facts, cfg_.profile.precision.paths, weights_->embed_on_host,
                         batch_logits_rows_, cfg.max_slots, reserved_pages, true, sizeof(StepInDev),
                         sizeof(StepOutDev));

    fixed_arena_.resize(fl.total_bytes, stream);
    CUDA_CHECK(cudaMemsetAsync(fixed_arena_.data(), 0, fixed_arena_.capacity_bytes(), stream));
    auto* fbase = static_cast<std::byte*>(fixed_arena_.data());
    dev_step_in_ = reinterpret_cast<StepInDev*>(fbase + fl.off_in);
    dev_step_out_ = reinterpret_cast<StepOutDev*>(fbase + fl.off_out);
    dev_batch_logits_ = reinterpret_cast<float*>(fbase + fl.off_logits);
    dev_final_h_ = reinterpret_cast<__nv_bfloat16*>(fbase + fl.off_final_h);
    dev_embed_stage_ = fl.emb_stage_bytes > 0
                           ? reinterpret_cast<__nv_bfloat16*>(fbase + fl.off_emb_stage)
                           : nullptr;
    dev_block_tables_ = reinterpret_cast<int32_t*>(fbase + fl.off_bt);
    dev_batch_slots_ = reinterpret_cast<kernels::SlotInput*>(fbase + fl.off_slots);
    dev_batch_trees_ = reinterpret_cast<kernels::TreeSpec*>(fbase + fl.off_trees);
    dev_tree_spec_ = reinterpret_cast<kernels::TreeSpec*>(fbase + fl.off_tree_spec);
    dev_gdn_head_counters_ = reinterpret_cast<int32_t*>(fbase + fl.off_gdn_cnt);
    router_scratch_ = fl.router_ws.scratch_bytes > 0 ? (fbase + fl.off_r_ws) : nullptr;
    router_scratch_bytes_ = fl.router_ws.scratch_bytes;
    router_counters_ =
        fl.router_ws.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(fbase + fl.off_r_cnt)
                                       : nullptr;
    router_counter_bytes_ = fl.router_ws.counter_bytes;
    moe_scratch_ = fl.moe_ws.scratch_bytes > 0 ? (fbase + fl.off_m_ws) : nullptr;
    moe_scratch_bytes_ = fl.moe_ws.scratch_bytes;
    moe_counters_ =
        fl.moe_ws.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(fbase + fl.off_m_cnt) : nullptr;
    moe_counter_bytes_ = fl.moe_ws.counter_bytes;
    dev_topk_ids_ = reinterpret_cast<int32_t*>(fbase + fl.off_topk_ids);
    dev_topk_vals_ = reinterpret_cast<float*>(fbase + fl.off_topk_vals);

    step_io_.allocate(false, "qwen35: StepIn/StepOut fell back to pageable host memory");

    drain_prefill_tok_ring();
    host_prefill_tokens_ = {nullptr, nullptr};
    prefill_tok_cap_ = 0;
    rope_pos_delta_.fill(0);

    const int tok_cap = std::max(64, kv_.max_ctx > 0
                                         ? std::min(cfg_.profile.prefill_chunk_tokens, kv_.max_ctx)
                                         : cfg_.profile.prefill_chunk_tokens);
    const std::size_t slot_bytes =
        math::align_up(static_cast<std::size_t>(tok_cap) * sizeof(int32_t), k_align);
    if (auto p = cuda::try_pin(2u * slot_bytes)) {
        prefill_tok_pinned_ = std::move(*p);
        auto* tok_base = prefill_tok_pinned_.data();
        host_prefill_tokens_[0] = reinterpret_cast<int32_t*>(tok_base);
        host_prefill_tokens_[1] = reinterpret_cast<int32_t*>(tok_base + slot_bytes);
        prefill_tok_cap_ = tok_cap;
    } else {
        prefill_tok_pinned_.reset();
        perf::state().note("unpinned_host", "qwen35: prefill token staging fell back to pageable");
    }

    const std::size_t sp_draft_b =
        math::align_up(sizeof(int32_t) * (1u + static_cast<std::size_t>(k_max_step_rows)), k_align);
    const std::size_t sp_trees_b = math::align_up(
        static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec), k_align);
    const std::size_t sp_tmeta_b = math::align_up(sizeof(draft::TreeDraftMeta), k_align);
    const std::size_t sp_page_upd_b =
        math::align_up(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t), k_align);
    const std::size_t spec_io_bytes = sp_draft_b + sp_trees_b + sp_tmeta_b + sp_page_upd_b;
    if (auto sp = cuda::try_pin(spec_io_bytes)) {
        spec_io_pinned_ = std::move(*sp);
    } else {
        perf::state().note("unpinned_host", "qwen35: spec IO staging fell back to pageable");
        spec_io_pinned_ = cuda::PinnedHost::unpinned(spec_io_bytes);
    }
    auto* sp_base = spec_io_pinned_.data();
    host_draft_count_ = reinterpret_cast<int32_t*>(sp_base);
    host_draft_tokens_ = host_draft_count_ + 1;
    host_batch_trees_ = reinterpret_cast<kernels::TreeSpec*>(sp_base + sp_draft_b);
    host_tree_meta_ = reinterpret_cast<draft::TreeDraftMeta*>(sp_base + sp_draft_b + sp_trees_b);
    host_page_updates_ =
        reinterpret_cast<int32_t*>(sp_base + sp_draft_b + sp_trees_b + sp_tmeta_b);

    slots_.init(cfg.max_slots, checkpoint_slots, reserved_pages, dev_block_tables_);
    std::vector<int32_t> identity_pages(static_cast<std::size_t>(reserved_pages));
    std::iota(identity_pages.begin(), identity_pages.end(), 0);
    for (int s = 0; s < slots_.max_slots; ++s) {
        slots_.set_slot_pages(s, identity_pages, stream);
    }

    allocate_gdn_stash(batch_logits_rows_);

    sampler_.init(model_.vocab_size, slots_.max_slots, batch_logits_rows_, stream, 0.0f,
                  kernels::head::pruned::k_max_batch_rows, k_graph_top_k);

    if (num_taps_ > 0) ensure_taps_capacity(batch_logits_rows_, num_taps_);
    allocate_scratch();
    batch_pool_initialized_ = true;
    cuda::sync_setup(stream);
}

int Model::grow_kv_pages(int target_pages, int min_target_pages) {
    if (!batch_pool_initialized_ || !kv_vmm_) return kv_.mapped_pages;
    return kv_.grow_pages(target_pages, min_target_pages, elastic_kv_args(true)).mapped_pages;
}

void Model::ensure_unpaged_kv_pages(int needed_tokens) {
    const int need_pages =
        math::ceil_div(std::max(1, needed_tokens), kernels::attn::k_kv_page_tokens);
    if (need_pages <= kv_.mapped_pages) return;
    const int mapped = grow_kv_pages(need_pages);
    SEPPIA_CHECK(mapped >= need_pages, "qwen35: failed to grow VMM KV pages for unpaged execution");
}

void Model::recover() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->recover(stream_.get());
    }
}

int Model::shrink_kv_pages(int target_pages, bool release_to_driver) {
    if (!batch_pool_initialized_ || !kv_vmm_) return kv_.mapped_pages;
    return kv_.shrink_pages(target_pages, release_to_driver, elastic_kv_args(true)).mapped_pages;
}

void Model::clamp_max_ctx_tokens(int new_max_ctx_tokens) { kv_.clamp_max_ctx(new_max_ctx_tokens); }

void Model::reset_state() {
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (pending_spill_settle_rows_ > 0) {
            weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
            pending_spill_settle_rows_ = 0;
        }
        weights_->spill_moe->recover(stream);
    }
    if (gdn_arena_.capacity_bytes() > 0) {
        CUDA_CHECK(cudaMemsetAsync(gdn_arena_.data(), 0, gdn_arena_.capacity_bytes(), stream));
    }
    if (seal_arena_.capacity_bytes() > 0) {
        CUDA_CHECK(cudaMemsetAsync(seal_arena_.data(), 0, seal_arena_.capacity_bytes(), stream));
    }
    drain_prefill_tok_ring();
    rope_pos_delta_.fill(0);
    pending_gdn_.reset();
    for (int s = 0; s < slots_.max_slots; ++s) sampler_.reset_slot(s, stream);
}

void Model::reset_slot(int32_t slot_id) {
    if (!batch_pool_initialized_) {
        reset_state();
        return;
    }
    SEPPIA_CHECK(slot_id >= 0 && slot_id < slots_.max_slots,
                 "qwen35::reset_slot: slot_id out of range");
    model::reset_slot_lifecycle(
        kv_, slots_, sampler_, slot_id, stream_.get(),
        [this](Stream s) { flush_pending_gdn_if_needed(s); },
        [this](int32_t sid, Stream s) {
            reset_gdn_slot(sid, s);
            rope_pos_delta_[static_cast<std::size_t>(sid)] = 0;
        });
}

void Model::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::set_slot_pages: pool not initialized");
    slots_.set_slot_pages(slot_id, page_ids, stream_.get());
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    if (!batch_pool_initialized_) return;
    model::set_slot_modifiers(sampler_, slot_id, sampling, history_tokens, stream_.get());
}

void Model::copy_slot(SlotRef dst, SlotRef src) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::copy_slot: pool not initialized");
    const int d_phys = slots_.resolve_phys_slot(dst);
    const int s_phys = slots_.resolve_phys_slot(src);
    if (d_phys == s_phys) return;

    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    const auto bu = static_cast<std::size_t>(pending_gdn_.cur_bank() & 1);
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);

    std::vector<cuda::DmaCopy> ops;
    ops.reserve(static_cast<std::size_t>(num_gdn_) * 3u);
    for (int g = 0; g < num_gdn_; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* sc = gdn_conv_[bu][gi] +
                          static_cast<std::size_t>(s_phys) * gdn_conv_slot_stride_elems_;
        for (int b = 0; b < 2; ++b) {
            float* dc = gdn_conv_[static_cast<std::size_t>(b)][gi] +
                        static_cast<std::size_t>(d_phys) * gdn_conv_slot_stride_elems_;
            ops.push_back(cuda::DmaCopy{dc, sc, conv_b});
        }
        const float* sr =
            gdn_rec_[gi] + static_cast<std::size_t>(s_phys) * gdn_rec_slot_stride_elems_;
        float* dr = gdn_rec_[gi] + static_cast<std::size_t>(d_phys) * gdn_rec_slot_stride_elems_;
        ops.push_back(cuda::DmaCopy{dr, sr, rec_b});
    }
    if (!ops.empty()) dma_batch_.copy_async(ops, stream);
    kv_.copy_seal_slot(d_phys, s_phys, stream);
    rope_pos_delta_[static_cast<std::size_t>(d_phys)] =
        rope_pos_delta_[static_cast<std::size_t>(s_phys)];
}

void Model::copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::copy_kv_pages: pool not initialized");
    kv_.copy_kv_pages(dst_pages, src_pages, stream_.get());
}

void Model::prepare_transfer(Stream stream, std::optional<SlotRef>) {
    flush_pending_gdn_if_needed(stream);
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot,
                                  StateBundle& out_bundle) const {
    out_bundle = StateBundle{};
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::describe_state_bundle: pool not initialized");
    const std::optional<int> phys_slot =
        state_slot.has_value() ? std::optional<int>{slots_.resolve_phys_slot(*state_slot)}
                               : std::nullopt;
    cuda::PackPlan& plan = out_bundle.vram_segments;
    plan.segments.reserve(static_cast<std::size_t>(num_full_) * 3u +
                          static_cast<std::size_t>(num_gdn_) * 2u + 32u);
    kv_.describe_kv_segments(page_ids, phys_slot, plan);

    out_bundle.host_mirror_bytes = host_kv_pages_bytes(page_ids);
    out_bundle.requires_host_visible_sync = (out_bundle.host_mirror_bytes > 0);
    out_bundle.family_magic = k_qwen35_state_magic;
    out_bundle.schema_version = k_qwen35_state_schema_version;

    if (phys_slot.has_value()) {
        const int phys = *phys_slot;
        const auto bank = static_cast<std::size_t>(pending_gdn_.cur_bank() & 1);
        const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);
        for (int g = 0; g < num_gdn_; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            plan.push(gdn_conv_[bank][gi] +
                          static_cast<std::size_t>(phys) * gdn_conv_slot_stride_elems_,
                      conv_b);
            plan.push(gdn_rec_[gi] + static_cast<std::size_t>(phys) * gdn_rec_slot_stride_elems_,
                      rec_b);
        }
        const uint64_t delta_bits =
            static_cast<uint64_t>(rope_pos_delta_[static_cast<std::size_t>(phys)]);
        out_bundle.slot_metadata = {
            static_cast<int32_t>(k_qwen35_state_magic),
            static_cast<int32_t>(k_qwen35_state_schema_version),
            static_cast<int32_t>(delta_bits & 0xFFFFFFFFULL),
            static_cast<int32_t>((delta_bits >> 32) & 0xFFFFFFFFULL),
        };
    }
    return !out_bundle.empty();
}

void Model::finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    if (!state_slot.has_value() || num_gdn_ <= 0) return;
    const int phys = slots_.resolve_phys_slot(*state_slot);
    const auto src_bank = static_cast<std::size_t>(pending_gdn_.cur_bank() & 1);
    const auto dst_bank = src_bank ^ 1u;
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    const std::size_t slot_off = static_cast<std::size_t>(phys) * gdn_conv_slot_stride_elems_;
    std::vector<cuda::DmaCopy> ops;
    ops.reserve(static_cast<std::size_t>(num_gdn_));
    for (int g = 0; g < num_gdn_; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        ops.push_back(cuda::DmaCopy{
            gdn_conv_[dst_bank][gi] + slot_off,
            gdn_conv_[src_bank][gi] + slot_off,
            conv_b,
        });
    }
    dma_batch_.copy_async(ops, stream);
}

bool Model::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    if (!batch_pool_initialized_) return false;
    const int phys = try_resolve_phys_slot(slots_, state_slot);
    if (phys < 0) return false;
    const bool has_slot_state = num_gdn_ > 0 || kv::is_sealed(kv_.format);
    if (metadata.empty()) return !has_slot_state;
    if (metadata.size() != k_qwen35_slot_meta_words) return false;
    if (static_cast<uint32_t>(metadata[0]) != k_qwen35_state_magic) return false;
    if (static_cast<uint32_t>(metadata[1]) != k_qwen35_state_schema_version) return false;
    const uint64_t lo = static_cast<uint32_t>(metadata[2]);
    const uint64_t hi = static_cast<uint32_t>(metadata[3]);
    const int64_t delta = static_cast<int64_t>(lo | (hi << 32));
    const int64_t max_ctx = static_cast<int64_t>(
        std::max({cfg_.max_ctx_tokens, cfg_.cap_ctx_tokens, model_.max_position_embeddings, 1}));
    if (delta > 0 || delta < -max_ctx) return false;
    rope_pos_delta_[static_cast<std::size_t>(phys)] = delta;
    return true;
}

bool Model::sleep_to_ram(std::size_t ram_floor_bytes) {
    if (weights_ == nullptr) return false;
    return model::sleep_heap_to_ram(
        weights_->heap, ram_floor_bytes, stream_.get(),
        [this](Stream s) { flush_pending_gdn_if_needed(s); }, [this] { clear_caches(); });
}

bool Model::wake_from_ram() {
    if (weights_ == nullptr) return false;
    return model::wake_heap_from_ram(weights_->heap, stream_.get());
}

KvMemoryStats Model::kv_memory_stats() const noexcept {
    if (!batch_pool_initialized_) return {};
    const std::size_t arena_b = kv_vmm_ ? 0u : kv_arena_.capacity_bytes();
    return kv_.kv_memory_stats(arena_b, arena_b);
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

}  // namespace seppia::models::qwen35
