#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "models/common/weight_layout.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;
constexpr uint32_t k_qwen4_bundle_magic = 0x51573430u;
constexpr uint32_t k_qwen4_bundle_schema_version = 1u;
constexpr std::size_t k_qwen4_slot_meta_header_words = 5u;

std::optional<int> try_resolve_phys_slot(const model::KvSlots& slots, SlotRef ref) noexcept {
    if (ref.kind == SlotKind::active) {
        if (ref.id < 0 || ref.id >= slots.max_slots) return std::nullopt;
        return ref.id;
    }
    if (ref.kind == SlotKind::checkpoint) {
        if (ref.id < 0 || ref.id >= slots.checkpoint_slots) return std::nullopt;
        return slots.max_slots + ref.id;
    }
    return std::nullopt;
}

}  // namespace

std::size_t Model::kv_page_bytes_total() const noexcept {
    const KvLayerBytes pb =
        single_layer_kv_bytes(state_->kv.format, kernels::attn::k_kv_page_tokens, model_);
    return static_cast<std::size_t>(state_->kv.num_layers) * pb.sum();
}

std::size_t Model::measure_slot_state_bytes() const noexcept {
    return estimate_slot_state_bytes(model_, state_->kv.format, state_->has_ple,
                                     state_->slots.max_pages_per_slot) +
           models::Sampler::per_slot_state_bytes(model_.vocab_size);
}

std::size_t Model::measure_spec_verify_row_bytes() const noexcept {
    return estimate_spec_verify_row_bytes(model_, state_->kv.format, state_->has_ple, num_taps_) +
           models::Sampler::per_verify_row_bytes(model_.vocab_size);
}

BatchSpec Model::batch_spec() const noexcept {
    BatchSpec s{};
    const bool has_rec =
        state_->num_gdn > 0 || state_->has_ple || kv::is_sealed(state_->kv.format);
    s.branch_mode = has_rec ? BranchMode::checkpointed : BranchMode::any_page;
    s.page_tokens = kernels::attn::k_kv_page_tokens;
    s.min_prefix_align_tokens = kernels::attn::k_kv_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->slots.max_slots : k_max_active_slots;
    s.recommended_max_slots = 32;
    s.max_kv_pages = state_->kv.max_pages;
    s.mapped_kv_pages = state_->kv.mapped_pages;
    s.checkpoint_slots = state_->batch_pool_initialized
                             ? state_->slots.checkpoint_slots
                             : (has_rec ? k_max_checkpoint_slots : 0);
    s.kv_page_bytes = kv_page_bytes_total();
    s.slot_state_bytes = measure_slot_state_bytes();
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->slots.max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes = s.slot_state_bytes > (sampler_slot_b + bt_b)
                             ? (s.slot_state_bytes - sampler_slot_b - bt_b)
                             : 0;
    s.max_neural_spec_slots =
        (drafter_ != nullptr) ? std::min(s.max_slots, drafter_->slot_caps().max_neural_slots) : 0;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : k_max_spec_verify_rows;
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        s.max_neural_spec_slots = std::min(s.max_neural_spec_slots, s.max_slots);
    }
    s.spec_verify_row_bytes = measure_spec_verify_row_bytes();
    if (state_ != nullptr && state_->batch_pool_initialized && state_->slots.max_slots >= 2 &&
        state_->slots.dev_block_tables != nullptr && state_->dev_batch_logits != nullptr &&
        state_->host_prefill_tokens_pinned[0] != nullptr) {
        s.packed_prefill_cap_tokens = std::min(prefill_chunk_cap(), state_->prefill_tok_ring_cap);
    }
    s.has_offloaded_experts =
        (weights_ != nullptr &&
         (cfg_.memory_plan.has_spilled_experts || weights_->moe_cache.is_degraded() ||
          (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0)));
    s.supports_device_drafts =
        weights_ != nullptr &&
        supports_device_drafts(weights_->embed_on_host, state_->has_ple, weights_->ple_uva.active());
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int gdn_ck = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    s.supports_batch_trees =
        s.supports_device_drafts && (state_->num_gdn == 0 || (gdn_hd == 128 && gdn_ck == 4));
    return s;
}

void Model::allocate_gdn_stash(int max_rows) {
    max_rows = std::max(max_rows, 1);
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const bool sealed = kv::is_sealed(state_->kv.format);
    const int num_full = state_->kv.num_layers;

    Bump sb = Bump::measure();
    std::array<std::vector<std::size_t>, 2> qkv_off{};
    std::array<std::vector<std::size_t>, 2> cin_off{};
    std::array<std::vector<std::size_t>, 2> a_off{};
    std::array<std::vector<std::size_t>, 2> b_off{};
    const std::size_t qkv_b =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(qkv_dim) *
        sizeof(__nv_bfloat16);
    const std::size_t ab_b =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(v_heads) *
        sizeof(__nv_bfloat16);
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        qkv_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        cin_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        a_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        b_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            qkv_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            cin_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            a_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
            b_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
        }
    }
    const std::size_t ple_b = state_->has_ple
                                  ? static_cast<std::size_t>(max_rows) *
                                        static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16)
                                  : 0;
    const std::size_t ple_off = ple_b > 0 ? model::bump_offset(sb, ple_b, k_align) : 0;
    std::array<std::size_t, kv::k_max_full_visits> qsa_off{};
    std::array<std::size_t, kv::k_max_full_visits> seal_off{};
    const std::size_t qsa_b = static_cast<std::size_t>(max_rows) *
                              static_cast<std::size_t>(idx_kv_heads * idx_hd) *
                              sizeof(__nv_bfloat16);
    const std::size_t seal_b =
        sealed ? static_cast<std::size_t>(max_rows) * 2u *
                     static_cast<std::size_t>(model_.kv_heads * model_.head_dim) * sizeof(uint16_t)
               : 0;
    for (int f = 0; f < num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        qsa_off[fi] = model::bump_offset(sb, qsa_b, k_align);
        if (seal_b > 0) seal_off[fi] = model::bump_offset(sb, seal_b, k_align);
    }
    const std::size_t qsa_ptrs_b = static_cast<std::size_t>(num_full) * sizeof(uint16_t*);
    const std::size_t qsa_ptrs_off =
        qsa_ptrs_b > 0 ? model::bump_offset(sb, qsa_ptrs_b, k_align) : 0;
    const std::size_t desc_b =
        static_cast<std::size_t>(state_->num_gdn) * sizeof(kernels::gdn::CommitLayerArgs);
    std::array<std::size_t, 2> desc_off{};
    for (int bank = 0; bank < 2; ++bank) {
        desc_off[static_cast<std::size_t>(bank)] =
            desc_b > 0 ? model::bump_offset(sb, desc_b, k_align) : 0;
    }
    const std::size_t flush_tc_off = model::bump_offset(sb, sizeof(kernels::TreeCommit), k_align);
    const std::size_t flush_slots_off = model::bump_offset(sb, sizeof(kernels::SlotInput), k_align);
    const std::size_t flush_acc_off = model::bump_offset(sb, sizeof(int32_t), k_align);

    state_->gdn_stash_arena.resize(sb.used_bytes(k_align), stream_.get());
    state_->gdn_stash_max_rows = max_rows;
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        state_->gdn_qkv_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_conv_in_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_a_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_b_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_qkv_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(qkv_off[bu][gi]));
            state_->gdn_conv_in_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(cin_off[bu][gi]));
            state_->gdn_a_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(a_off[bu][gi]));
            state_->gdn_b_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(b_off[bu][gi]));
        }
        state_->dev_gdn_commit_descs[bu] =
            desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerArgs*>(
                             state_->gdn_stash_arena.at(desc_off[bu]))
                       : nullptr;
    }
    state_->ple_conv_in_stash =
        ple_b > 0 ? reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(ple_off)) : nullptr;
    std::array<uint16_t*, kv::k_max_full_visits> host_qsa_ptrs{};
    for (int f = 0; f < num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->qsa_k_idx_stash[fi] =
            reinterpret_cast<__nv_bfloat16*>(state_->gdn_stash_arena.at(qsa_off[fi]));
        host_qsa_ptrs[fi] = reinterpret_cast<uint16_t*>(state_->qsa_k_idx_stash[fi]);
        state_->seal_kv_stash[fi] =
            seal_b > 0 ? state_->gdn_stash_arena.at(seal_off[fi]) : nullptr;
    }
    state_->dev_qsa_k_idx_ptrs =
        qsa_ptrs_b > 0 ? reinterpret_cast<uint16_t**>(state_->gdn_stash_arena.at(qsa_ptrs_off))
                       : nullptr;
    state_->dev_flush_tree_commit =
        reinterpret_cast<kernels::TreeCommit*>(state_->gdn_stash_arena.at(flush_tc_off));
    state_->dev_flush_gdn_slots =
        reinterpret_cast<kernels::SlotInput*>(state_->gdn_stash_arena.at(flush_slots_off));
    state_->dev_flush_gdn_accepted =
        reinterpret_cast<int32_t*>(state_->gdn_stash_arena.at(flush_acc_off));
    if (num_full > 0 && state_->dev_qsa_k_idx_ptrs != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_qsa_k_idx_ptrs, host_qsa_ptrs.data(),
                                   static_cast<std::size_t>(num_full) * sizeof(uint16_t*),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    state_->pending_gdn.init(std::max(1, state_->slots.max_slots), stream_.get());
    state_->pending_gdn.reset();
    populate_gdn_commit_descs();
}

void Model::populate_gdn_commit_descs() {
    if (state_->num_gdn <= 0 || state_->dev_gdn_commit_descs[0] == nullptr ||
        state_->gdn_qkv_stash[0].empty()) {
        return;
    }
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    std::vector<kernels::gdn::CommitLayerArgs> descs;
    descs.reserve(static_cast<std::size_t>(state_->num_gdn));
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        descs.clear();
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (lw.full_attn) continue;
            const auto gi = static_cast<std::size_t>(gdn_index(il, full_iv));
            kernels::gdn::CommitLayerArgs d{};
            d.qkv_conv = state_->gdn_qkv_stash[bu][gi];
            d.conv_in = state_->gdn_conv_in_stash[bu][gi];
            d.a = state_->gdn_a_stash[bu][gi];
            d.b = state_->gdn_b_stash[bu][gi];
            d.a_log = lw.gdn.a_log;
            d.dt_bias = lw.gdn.dt_bias;
            d.conv_state = state_->gdn_conv[bu][gi];
            d.rec_state = state_->gdn_rec[gi];
            d.qkv_stride = qkv_dim;
            d.ba_stride = v_heads;
            d.a_is_neg_exp = lw.gdn.a_is_neg_exp;
            d.conv_slot_stride_elems = state_->gdn_conv_slot_stride;
            d.rec_slot_stride_elems = state_->gdn_rec_slot_stride;
            descs.push_back(d);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_gdn_commit_descs[bu], descs.data(),
                                   descs.size() * sizeof(kernels::gdn::CommitLayerArgs),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    cuda::sync_setup(stream_.get());
}

void Model::flush_pending_gdn_if_needed(Stream stream) {
    if (!state_ || !state_->pending_gdn.has_pending()) return;
    Stream s = stream != nullptr ? stream : stream_.get();
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
    const kernels::gdn::HeadMap head_map = first_gdn_head_map(*weights_);
    const std::size_t conv_b =
        static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);

    state_->pending_gdn.flush(
        s,
        [&](const spec::PendingSoloUpload& up) {
            const int bank = up.bank & 1;
            const auto bu = static_cast<std::size_t>(bank);
            if (state_->num_gdn <= 0 || up.count <= 0 ||
                state_->dev_gdn_commit_descs[bu] == nullptr) {
                return;
            }
            const kernels::gdn::Shape shape = make_gdn_shape(
                model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, head_map, 1, l2_persist_on);
            kernels::gdn::commit_all_layers(shape, state_->dev_gdn_commit_descs[bu],
                                            state_->num_gdn, up.commit_dev, 0, s);
            if (bank == 1) {
                for (int g = 0; g < state_->num_gdn; ++g) {
                    const auto gi = static_cast<std::size_t>(g);
                    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi], state_->gdn_conv[1][gi],
                                               conv_b, cudaMemcpyDeviceToDevice, s));
                }
            }
        },
        [&](const spec::PendingBatchUpload& up) {
            const int bank = up.bank & 1;
            const auto bu = static_cast<std::size_t>(bank);
            if (state_->num_gdn <= 0 || up.bucket_slots <= 0 ||
                state_->dev_gdn_commit_descs[bu] == nullptr) {
                return;
            }
            const kernels::gdn::Shape shape =
                make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, head_map,
                               std::max(1, up.active_count), l2_persist_on);
            kernels::gdn::commit_all_layers_slots(
                shape, state_->dev_gdn_commit_descs[bu], state_->num_gdn, up.slots_dev,
                up.accepted_dev, up.bucket_slots, s, up.has_trees ? up.commits_dev : nullptr);
            if (bank == 1) {
                for (const kernels::SlotInput& sl : up.host_slots) {
                    if (sl.slot_id < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(sl.slot_id) *
                        static_cast<std::size_t>(state_->gdn_conv_slot_stride);
                    for (int g = 0; g < state_->num_gdn; ++g) {
                        const auto gi = static_cast<std::size_t>(g);
                        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi] + off,
                                                   state_->gdn_conv[1][gi] + off, conv_b,
                                                   cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
        });

    if (state_->step_in_dev != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->prev_tree_commit.count, 0, sizeof(int32_t),
                                   s));
        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev->prev_slot_accepted, 0,
                                   sizeof(state_->step_in_dev->prev_slot_accepted), s));
        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev->prev_slot_commits, 0,
                                   sizeof(state_->step_in_dev->prev_slot_commits), s));
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->cur_gdn_bank, 0, sizeof(int32_t), s));
    }
    if (StepInDev* hin = state_->step_io.in_host()) {
        wait_step_in_consumed();
        hin->prev_tree_commit.count = 0;
        std::memset(hin->prev_slot_accepted, 0, sizeof(hin->prev_slot_accepted));
        for (auto& c : hin->prev_slot_commits) c = {};
        hin->cur_gdn_bank = 0;
    }
}

void Model::allocate_batch_state(const PoolConfig& cfg) {
    (void)cfg;
    const int slots = std::max(1, state_->slots.max_slots);
    const int ckpt_slots = std::max(0, state_->slots.checkpoint_slots);
    const int total_slots = slots + ckpt_slots;
    const int raw_max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int max_rows =
        std::max(raw_max_rows, static_cast<int>(pick_step_row_bucket(raw_max_rows)));
    const int pages_per_slot = std::max(1, state_->slots.max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

    int32_t* dev_bt = nullptr;
    {
        Bump b = Bump::measure();
        const std::size_t o_bt = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(pages_per_slot) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_ple_prev = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(k_max_ple_ngram) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_toks =
            model::bump_offset(b, static_cast<std::size_t>(max_rows) * sizeof(int32_t), k_align);
        const std::size_t o_trees = model::bump_offset(
            b, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec), k_align);
        const std::size_t o_emb =
            weights_->embed_on_host
                ? model::bump_offset(b, static_cast<std::size_t>(max_rows) *
                                            static_cast<std::size_t>(model_.hidden) *
                                            sizeof(__nv_bfloat16),
                                     k_align)
                : 0;
        const std::size_t o_logits = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(model_.vocab_size) *
                   sizeof(float),
            k_align);
        const std::size_t taps_b =
            num_taps_ > 0 ? static_cast<std::size_t>(max_rows) *
                                static_cast<std::size_t>(num_taps_) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                          : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align) : 0;

        state_->slot_meta_arena.resize(b.used_bytes(k_align), stream_.get());
        dev_bt = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_slot_ple_prev =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_ple_prev));
        state_->dev_batch_tokens = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_toks));
        state_->dev_batch_slot_trees =
            reinterpret_cast<kernels::TreeSpec*>(state_->slot_meta_arena.at(o_trees));
        state_->dev_batch_embed_stage =
            weights_->embed_on_host
                ? reinterpret_cast<__nv_bfloat16*>(state_->slot_meta_arena.at(o_emb))
                : nullptr;
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->dev_batch_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps)) : nullptr;
        CUDA_CHECK(cudaMemsetAsync(dev_bt, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
    }

    {
        int ring_cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        if (state_->kv.max_ctx > 0) ring_cap = std::min(ring_cap, state_->kv.max_ctx);
        if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
            ring_cap = std::min(ring_cap, state_->ple_max_stage_tokens);
        }
        state_->prefill_tok_ring_cap = ring_cap;

        for (std::size_t i = 0; i < state_->prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i]) {
                cuda::sync_stage(state_->prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        state_->prefill_tok_ring_slot = 0;

        Bump hb = Bump::measure();
        const std::size_t ho_toks =
            model::bump_offset(hb, static_cast<std::size_t>(max_rows) * sizeof(int32_t), k_align);
        const std::size_t ho_ple = model::bump_offset(
            hb, static_cast<std::size_t>(slots) * static_cast<std::size_t>(k_max_ple_ngram) *
                    sizeof(int32_t),
            k_align);
        const std::size_t ho_emb =
            weights_->embed_on_host
                ? model::bump_offset(hb, static_cast<std::size_t>(max_rows) *
                                             static_cast<std::size_t>(model_.hidden) *
                                             sizeof(__nv_bfloat16),
                                     k_align)
                : 0;
        const std::size_t flush_slots_b = sizeof(kernels::SlotInput);
        const std::size_t flush_acc_b = sizeof(int32_t);
        const std::size_t batch_trees_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec);
        const std::size_t ho_flush_slots = model::bump_offset(hb, flush_slots_b, k_align);
        const std::size_t ho_flush_acc = model::bump_offset(hb, flush_acc_b, k_align);
        const std::size_t ho_batch_trees = model::bump_offset(hb, batch_trees_b, k_align);
        const std::size_t ho_flush_tc = model::bump_offset(hb, sizeof(kernels::TreeCommit), k_align);
        const std::size_t prefill_tok_bytes = static_cast<std::size_t>(ring_cap) * sizeof(int32_t);
        const std::size_t prefill_ple_bytes = static_cast<std::size_t>(slots) *
                                              static_cast<std::size_t>(k_max_ple_ngram) *
                                              sizeof(int32_t);
        const std::size_t ho_prefill_tok0 = model::bump_offset(hb, prefill_tok_bytes, k_align);
        const std::size_t ho_prefill_tok1 = model::bump_offset(hb, prefill_tok_bytes, k_align);
        const std::size_t ho_prefill_ple0 = model::bump_offset(hb, prefill_ple_bytes, k_align);
        const std::size_t ho_prefill_ple1 = model::bump_offset(hb, prefill_ple_bytes, k_align);
        const std::size_t hbytes = hb.used_bytes(k_align);
        auto pinned = cuda::try_pin(hbytes);
        if (!pinned) {
            perf::state().note("unpinned_host",
                               "qwen4: batch_io_pinned fell back to pageable host RAM");
        }
        state_->batch_io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hbytes);
        auto* hbase = static_cast<std::byte*>(state_->batch_io_pinned.data());
        state_->host_batch_tokens_pinned = reinterpret_cast<int32_t*>(hbase + ho_toks);
        state_->host_slot_ple_prev_pinned = reinterpret_cast<int32_t*>(hbase + ho_ple);
        state_->host_batch_embed_stage_pinned =
            weights_->embed_on_host ? reinterpret_cast<__nv_bfloat16*>(hbase + ho_emb) : nullptr;
        state_->host_flush_gdn_slots_pinned =
            reinterpret_cast<kernels::SlotInput*>(hbase + ho_flush_slots);
        state_->host_flush_gdn_accepted_pinned = reinterpret_cast<int32_t*>(hbase + ho_flush_acc);
        state_->host_batch_slot_trees_pinned =
            reinterpret_cast<kernels::TreeSpec*>(hbase + ho_batch_trees);
        state_->host_flush_tree_commit_pinned =
            reinterpret_cast<kernels::TreeCommit*>(hbase + ho_flush_tc);
        state_->host_prefill_tokens_pinned[0] = reinterpret_cast<int32_t*>(hbase + ho_prefill_tok0);
        state_->host_prefill_tokens_pinned[1] = reinterpret_cast<int32_t*>(hbase + ho_prefill_tok1);
        state_->host_prefill_ple_prev_pinned[0] =
            reinterpret_cast<int32_t*>(hbase + ho_prefill_ple0);
        state_->host_prefill_ple_prev_pinned[1] =
            reinterpret_cast<int32_t*>(hbase + ho_prefill_ple1);
    }

    state_->pending_gdn.init(slots, stream_.get());
    if (max_rows > state_->gdn_stash_max_rows) {
        allocate_gdn_stash(max_rows);
    } else {
        populate_gdn_commit_descs();
    }

    if (state_->has_ple) {
        const PleParams& pp = weights_->ple_table.params();
        state_->batch_ple_row_ids.assign(
            static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(std::max(1, pp.n_heads)),
            0);
    } else {
        state_->batch_ple_row_ids.clear();
    }

    state_->slots.init(slots, ckpt_slots, pages_per_slot, dev_bt);
    state_->host_slot_ple_prev.assign(static_cast<std::size_t>(total_slots), {});
    for (auto& p : state_->host_slot_ple_prev) p.fill(-1);
    state_->rope_pos_delta.fill(0);

    state_->batch_sampler.init(model_.vocab_size, slots, max_rows, stream_.get(), 0.0f, max_rows,
                               k_graph_top_k);
}

void Model::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "qwen4::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1, "qwen4::init_batch_pool: reserved_kv_pages < 1");
    flush_pending_gdn_if_needed(stream_.get());
    clear_all_graphs();
    if (cfg.prefill_chunk_tokens > 0) {
        cfg_.profile.prefill_chunk_tokens =
            std::clamp(cfg.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    }
    const ElasticCtxBounds bounds =
        resolve_elastic_ctx_bounds(cfg, kernels::attn::k_kv_page_tokens);
    state_->slots.max_slots = cfg.max_slots;
    state_->slots.checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->slots.max_pages_per_slot = bounds.reserved_kv_pages;
    state_->fitted_spec_verify_rows =
        std::clamp(cfg.max_spec_verify_rows, 0, k_max_spec_verify_rows);

    const int total_ctx = bounds.reserved_ctx_tokens;
    const int init_ctx = cfg.initial_kv_pages > 0 ? bounds.initial_mapped_ctx_tokens : 0;
    init_pruned_unembed();
    allocate_state(total_ctx, init_ctx);
    allocate_batch_state(cfg);
    ensure_mega_rollback_arena();
    allocate_scratch();
    resize_mtp_drafter_ctx(drafter_, total_ctx);
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    kernels::dense::q8_1_prewarm_scratch(stream_.get());
    state_->batch_pool_initialized = true;
}

int Model::grow_kv_pages(int target_pages, int min_target_pages) {
    sync_pending_draft_prompt();
    std::array<Stream, 2> aux{};
    return state_->kv.grow_pages(target_pages, min_target_pages, make_elastic_kv_args(aux))
        .mapped_pages;
}

int Model::shrink_kv_pages(int target_pages, bool release_to_driver) {
    sync_pending_draft_prompt();
    std::array<Stream, 2> aux{};
    return state_->kv.shrink_pages(target_pages, release_to_driver, make_elastic_kv_args(aux))
        .mapped_pages;
}

void Model::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->slots.max_slots,
                 "qwen4::reset_slot: invalid slot");
    sync_pending_draft_prompt();
    model::reset_slot_lifecycle(
        state_->kv, state_->slots, state_->batch_sampler, slot_id, stream_.get(),
        [this](Stream s) { flush_pending_gdn_if_needed(s); },
        [this](int32_t sid, Stream s) {
            const auto su = static_cast<std::size_t>(sid);
            for (int bank = 0; bank < 2; ++bank) {
                const auto bu = static_cast<std::size_t>(bank);
                for (int g = 0; g < state_->num_gdn; ++g) {
                    const auto gi = static_cast<std::size_t>(g);
                    CUDA_CHECK(cudaMemsetAsync(
                        state_->gdn_conv[bu][gi] +
                            su * static_cast<std::size_t>(state_->gdn_conv_slot_stride),
                        0, static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float),
                        s));
                }
            }
            if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
                CUDA_CHECK(cudaMemsetAsync(
                    state_->gdn_rec_base +
                        su * static_cast<std::size_t>(state_->gdn_rec_slot_stride),
                    0, static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float), s));
            }
            if (state_->has_ple && state_->ple_conv != nullptr) {
                CUDA_CHECK(cudaMemsetAsync(
                    state_->ple_conv + su * static_cast<std::size_t>(state_->ple_conv_slot_stride),
                    0, static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float), s));
            }
            for (int f = 0; f < state_->kv.num_layers; ++f) {
                if (state_->qsa_k_tail[f] != nullptr) {
                    CUDA_CHECK(cudaMemsetAsync(
                        state_->qsa_k_tail[f] +
                            su * static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                        0, static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float),
                        s));
                }
            }
            if (su < state_->host_slot_ple_prev.size()) state_->host_slot_ple_prev[su].fill(-1);
            state_->rope_pos_delta[su] = 0;
        });
}

void Model::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    state_->slots.set_slot_pages(slot_id, page_ids, stream_.get());
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    model::set_slot_modifiers(state_->batch_sampler, slot_id, sampling, history_tokens,
                              stream_.get());
}

void Model::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
    const int dst = state_->slots.resolve_phys_slot(dst_ref);
    const int src = state_->slots.resolve_phys_slot(src_ref);
    if (dst == src) return;
    Stream s = stream_.get();
    flush_pending_gdn_if_needed(s);
    const auto du = static_cast<std::size_t>(dst);
    const auto su = static_cast<std::size_t>(src);
    const std::size_t conv_b =
        static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* src_ptr =
            state_->gdn_conv[0][gi] + su * static_cast<std::size_t>(state_->gdn_conv_slot_stride);
        for (int bank = 0; bank < 2; ++bank) {
            float* dst_ptr = state_->gdn_conv[static_cast<std::size_t>(bank)][gi] +
                             du * static_cast<std::size_t>(state_->gdn_conv_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_ptr, conv_b, cudaMemcpyDeviceToDevice, s));
        }
    }
    if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
        const std::size_t rec_b =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->gdn_rec_base + du * static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            state_->gdn_rec_base + su * static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            rec_b, cudaMemcpyDeviceToDevice, s));
    }
    if (state_->has_ple && state_->ple_conv != nullptr) {
        const std::size_t ple_b =
            static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->ple_conv + du * static_cast<std::size_t>(state_->ple_conv_slot_stride),
            state_->ple_conv + su * static_cast<std::size_t>(state_->ple_conv_slot_stride), ple_b,
            cudaMemcpyDeviceToDevice, s));
    }
    for (int f = 0; f < state_->kv.num_layers; ++f) {
        if (state_->qsa_k_tail[f] != nullptr) {
            const std::size_t tail_b =
                static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->qsa_k_tail[f] + du * static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                state_->qsa_k_tail[f] + su * static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                tail_b, cudaMemcpyDeviceToDevice, s));
        }
    }
    state_->kv.copy_seal_slot(dst, src, s);
    state_->slots.copy_slot_meta(dst, src);
    state_->host_slot_ple_prev[du] = state_->host_slot_ple_prev[su];
    state_->rope_pos_delta[du] = state_->rope_pos_delta[su];
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

void Model::copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
    state_->kv.copy_kv_pages(dst_pages, src_pages, stream_.get());
}

void Model::invalidate_kv_pages(std::span<const int32_t> page_ids) {
    if (state_) state_->kv.invalidate_kv_pages(page_ids, stream_.get());
}

std::size_t Model::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return state_ ? state_->kv.host_kv_pages_bytes(page_ids) : 0;
}

void Model::pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                               std::size_t len_bytes, std::byte* dst) const {
    if (state_) state_->kv.pack_host_kv_pages(page_ids, offset_bytes, len_bytes, dst);
}

void Model::unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                 std::size_t len_bytes, const std::byte* src) {
    if (state_) {
        state_->kv.unpack_host_kv_pages(page_ids, offset_bytes, len_bytes, src, stream_.get());
    }
}

KvResidentRuntimeStats Model::kv_resident_stats() const noexcept {
    return state_ ? state_->kv.kv_resident_stats() : KvResidentRuntimeStats{};
}

void Model::recover() {
    sync_pending_draft_prompt();
    drain_ple_staging();
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->recover(stream_.get());
    }
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host, int bitmask_stride_words) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    wait_step_in_consumed();
    return model::sample_slot_logits(state_->batch_sampler, slot_id, state_->slots.max_slots,
                                     state_->dev_batch_logits, state_->batch_logits_rows,
                                     state_->dev_logits, model_.vocab_size, sampling, bitmask_host,
                                     bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    wait_step_in_consumed();
    return model::sample_logits_row(state_->batch_sampler, slot_id, state_->slots.max_slots,
                                    logits_dev, state_->dev_batch_logits, logits_stride_elems,
                                    model_.vocab_size, row_idx, sampling, bitmask_host,
                                    bitmask_stride_words, stream_.get());
}

void Model::prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_gdn_if_needed(stream);
    }
    if (state_ && state_->kv.resident.is_active()) {
        state_->kv.resident.drain_d2h_host();
        cuda::sync_download(stream);
    }
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot,
                                  StateBundle& out_bundle) const {
    out_bundle = StateBundle{};
    out_bundle.family_magic = k_qwen4_bundle_magic;
    out_bundle.schema_version = k_qwen4_bundle_schema_version;
    out_bundle.host_mirror_bytes = host_kv_pages_bytes(page_ids);
    out_bundle.requires_host_visible_sync = (out_bundle.host_mirror_bytes > 0);
    if (state_ == nullptr) return !out_bundle.empty();

    const State& st = *state_;
    cuda::PackPlan& plan = out_bundle.vram_segments;
    plan.segments.reserve(static_cast<std::size_t>(st.kv.num_layers) * 4u + 64u);
    std::optional<int> phys_slot;
    if (state_slot.has_value()) {
        phys_slot = st.slots.resolve_phys_slot(*state_slot);
    }
    st.kv.describe_kv_segments(page_ids, phys_slot, plan);

    if (phys_slot.has_value()) {
        const auto su = static_cast<std::size_t>(*phys_slot);
        for (int g = 0; g < st.num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            if (st.gdn_conv_slot_stride > 0 && st.gdn_conv[0][gi] != nullptr) {
                const std::size_t cb =
                    static_cast<std::size_t>(st.gdn_conv_slot_stride) * sizeof(float);
                plan.push(
                    st.gdn_conv[0][gi] + su * static_cast<std::size_t>(st.gdn_conv_slot_stride),
                    cb);
            }
        }
        if (st.gdn_rec_base != nullptr && st.gdn_rec_slot_stride > 0) {
            const std::size_t rb = static_cast<std::size_t>(st.gdn_rec_slot_stride) * sizeof(float);
            plan.push(st.gdn_rec_base + su * static_cast<std::size_t>(st.gdn_rec_slot_stride), rb);
        }
        if (st.has_ple && st.ple_conv != nullptr) {
            const std::size_t plb =
                static_cast<std::size_t>(st.ple_conv_slot_stride) * sizeof(float);
            plan.push(st.ple_conv + su * static_cast<std::size_t>(st.ple_conv_slot_stride), plb);
        }
        for (int f = 0; f < st.kv.num_layers; ++f) {
            if (st.qsa_tail_slot_stride > 0 && st.qsa_k_tail[f] != nullptr) {
                const std::size_t tb =
                    static_cast<std::size_t>(st.qsa_tail_slot_stride) * sizeof(float);
                plan.push(
                    st.qsa_k_tail[f] + su * static_cast<std::size_t>(st.qsa_tail_slot_stride), tb);
            }
        }

        const uint64_t delta_bits = static_cast<uint64_t>(st.rope_pos_delta[su]);
        const bool has_ple_prev = su < st.host_slot_ple_prev.size();
        const std::size_t ple_count = has_ple_prev ? st.host_slot_ple_prev[su].size() : 0u;
        out_bundle.slot_metadata.reserve(k_qwen4_slot_meta_header_words + ple_count);
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(k_qwen4_bundle_magic));
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(k_qwen4_bundle_schema_version));
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(delta_bits & 0xFFFFFFFFULL));
        out_bundle.slot_metadata.push_back(
            static_cast<int32_t>((delta_bits >> 32) & 0xFFFFFFFFULL));
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(ple_count));
        if (ple_count > 0) {
            const auto& prev = st.host_slot_ple_prev[su];
            out_bundle.slot_metadata.insert(out_bundle.slot_metadata.end(), prev.begin(),
                                            prev.end());
        }
    }
    return !out_bundle.empty();
}

void Model::finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    if (!state_slot.has_value() || state_ == nullptr) return;
    Stream s = stream != nullptr ? stream : stream_.get();
    const int slot = state_->slots.resolve_phys_slot(*state_slot);
    if (state_->gdn_conv_slot_stride <= 0) return;
    const std::size_t cb = static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const std::size_t off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(state_->gdn_conv_slot_stride);
        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[1][gi] + off, state_->gdn_conv[0][gi] + off, cb,
                                   cudaMemcpyDeviceToDevice, s));
    }
}

bool Model::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    if (state_ == nullptr) return false;
    const std::optional<int> slot_opt = try_resolve_phys_slot(state_->slots, state_slot);
    if (!slot_opt.has_value()) return false;
    const bool has_slot_state =
        state_->num_gdn > 0 || state_->has_ple || kv::is_sealed(state_->kv.format);
    if (metadata.empty()) return !has_slot_state;
    if (metadata.size() < k_qwen4_slot_meta_header_words) return false;
    if (static_cast<uint32_t>(metadata[0]) != k_qwen4_bundle_magic) return false;
    if (static_cast<uint32_t>(metadata[1]) != k_qwen4_bundle_schema_version) return false;

    const auto su = static_cast<std::size_t>(*slot_opt);
    if (su >= state_->rope_pos_delta.size()) return false;

    const int32_t ple_count_i32 = metadata[4];
    if (ple_count_i32 < 0) return false;
    const auto ple_count = static_cast<std::size_t>(ple_count_i32);
    const bool has_ple_prev = su < state_->host_slot_ple_prev.size();
    const std::size_t expected_ple_count =
        has_ple_prev ? state_->host_slot_ple_prev[su].size() : 0u;
    if (ple_count != expected_ple_count) return false;
    if (metadata.size() != k_qwen4_slot_meta_header_words + ple_count) return false;

    for (std::size_t i = 0; i < ple_count; ++i) {
        const int32_t tok = metadata[k_qwen4_slot_meta_header_words + i];
        if (tok < -1 || (model_.vocab_size > 0 && tok >= model_.vocab_size)) return false;
    }

    const uint64_t lo = static_cast<uint32_t>(metadata[2]);
    const uint64_t hi = static_cast<uint32_t>(metadata[3]);
    state_->rope_pos_delta[su] = static_cast<int64_t>(lo | (hi << 32));
    if (has_ple_prev) {
        auto& prev = state_->host_slot_ple_prev[su];
        for (std::size_t i = 0; i < ple_count; ++i) {
            prev[i] = metadata[k_qwen4_slot_meta_header_words + i];
        }
    }
    return true;
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

}  // namespace seppia::models::qwen4
