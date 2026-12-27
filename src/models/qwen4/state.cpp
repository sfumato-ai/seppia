#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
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

int resolve_phys_slot(const State& st, SlotRef ref) {
    if (ref.kind == SlotKind::active) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < st.max_slots, "qwen4: active slot out of range");
        return ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < st.checkpoint_slots,
                 "qwen4: checkpoint slot out of range");
    return st.max_slots + ref.id;
}

void* byte_offset(void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

const void* byte_offset_const(const void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<const std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

}  // namespace

std::size_t Qwen4Runtime::kv_page_bytes_total() const noexcept {
    const KvLayerBytes pb =
        single_layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    return static_cast<std::size_t>(state_->num_full) * pb.sum();
}

std::size_t Qwen4Runtime::measure_slot_state_bytes() const noexcept {
    return estimate_slot_state_bytes(model_, state_->kv_fmt, state_->has_ple,
                                     state_->max_pages_per_slot) +
           models::Sampler::per_slot_state_bytes(model_.vocab_size);
}

std::size_t Qwen4Runtime::measure_spec_verify_row_bytes() const noexcept {
    return estimate_spec_verify_row_bytes(model_, state_->kv_fmt, state_->has_ple, num_taps_) +
           models::Sampler::per_verify_row_bytes(model_.vocab_size);
}

BatchSpec Qwen4Runtime::batch_spec() const noexcept {
    BatchSpec s{};
    const bool has_rec = state_->num_gdn > 0 || state_->has_ple || kv::is_sealed(state_->kv_fmt);
    s.branch_mode = has_rec ? BranchMode::checkpointed : BranchMode::any_page;
    s.page_tokens = kernels::attn::k_kv_page_tokens;
    s.min_prefix_align_tokens = kernels::attn::k_kv_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->max_slots : k_max_active_slots;
    s.recommended_max_slots = 32;
    s.max_kv_pages = state_->max_kv_pages;
    s.mapped_kv_pages = state_->mapped_kv_pages;
    s.checkpoint_slots = state_->batch_pool_initialized
                             ? state_->checkpoint_slots
                             : (has_rec ? k_max_checkpoint_slots : 0);
    s.kv_page_bytes = kv_page_bytes_total();
    s.slot_state_bytes = measure_slot_state_bytes();
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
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
    if (state_ != nullptr && state_->batch_pool_initialized && state_->max_slots >= 2 &&
        state_->dev_block_tables != nullptr && state_->dev_batch_logits != nullptr &&
        state_->host_prefill_tokens_pinned[0] != nullptr) {
        s.packed_prefill_cap_tokens = std::min(prefill_chunk_cap(), state_->prefill_tok_ring_cap);
    }
    s.has_offloaded_experts =
        (weights_ != nullptr &&
         (cfg_.memory_plan.has_spilled_experts || weights_->moe_cache.is_degraded() ||
          (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0)));
    s.supports_device_drafts =
        weights_ != nullptr && supports_device_drafts(weights_->embed_on_host, state_->has_ple,
                                                      weights_->ple_uva.active());
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int gdn_ck = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    s.supports_batch_trees =
        s.supports_device_drafts && (state_->num_gdn == 0 || (gdn_hd == 128 && gdn_ck == 4));
    return s;
}

void Qwen4Runtime::allocate_gdn_stash(int max_rows) {
    max_rows = std::max(max_rows, k_max_decode_m);
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const bool sealed = kv::is_sealed(state_->kv_fmt);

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
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        qsa_off[fi] = model::bump_offset(sb, qsa_b, k_align);
        if (seal_b > 0) seal_off[fi] = model::bump_offset(sb, seal_b, k_align);
    }
    const std::size_t qsa_ptrs_b = static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*);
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
    const std::size_t flush_slots_off = model::bump_offset(
        sb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput), k_align);
    const std::size_t flush_acc_off = model::bump_offset(
        sb, static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t), k_align);
    const std::size_t flush_commits_off = model::bump_offset(
        sb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit),
        k_align);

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
    for (int f = 0; f < state_->num_full; ++f) {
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
    state_->dev_flush_gdn_commits =
        reinterpret_cast<kernels::SlotTreeCommit*>(state_->gdn_stash_arena.at(flush_commits_off));
    if (state_->num_full > 0 && state_->dev_qsa_k_idx_ptrs != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_qsa_k_idx_ptrs, host_qsa_ptrs.data(),
            static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*), cudaMemcpyHostToDevice,
            stream_.get()));
    }
    state_->pending_gdn = {};
    populate_gdn_commit_descs();
}

void Qwen4Runtime::populate_gdn_commit_descs() {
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

void Qwen4Runtime::flush_pending_gdn_if_needed(Stream stream) {
    if (!state_) return;
    const PendingGdnState pending = state_->pending_gdn;
    if (!pending.solo_active && !pending.batch_active) return;
    state_->pending_gdn = {};
    Stream s = stream != nullptr ? stream : stream_.get();
    const int bank = pending.cur_bank & 1;
    const auto bu = static_cast<std::size_t>(bank);
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;

    if (pending.solo_active && state_->num_gdn > 0 && pending.solo_commit.count > 0 &&
        state_->dev_gdn_commit_descs[bu] != nullptr && state_->dev_flush_tree_commit != nullptr) {
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        if (state_->host_flush_tree_commit_pinned != nullptr) {
            *state_->host_flush_tree_commit_pinned = pending.solo_commit;
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit,
                                       state_->host_flush_tree_commit_pinned,
                                       sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, s));
            if (state_->ev_flush_gdn_h2d_done) {
                state_->ev_flush_gdn_h2d_done.record(s);
                state_->flush_gdn_h2d_in_flight = true;
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit, &pending.solo_commit,
                                       sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, s));
        }
        const kernels::gdn::Shape shape =
            make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, pending.head_map, 1,
                           l2_persist_on);
        kernels::gdn::commit_all_layers(shape, state_->dev_gdn_commit_descs[bu], state_->num_gdn,
                                        state_->dev_flush_tree_commit, 0, s);
        if (bank == 1) {
            const std::size_t conv_b =
                static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
            for (int g = 0; g < state_->num_gdn; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi], state_->gdn_conv[1][gi], conv_b,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    } else if (pending.batch_active && state_->num_gdn > 0 && pending.batch_bucket_slots > 0 &&
               state_->dev_gdn_commit_descs[bu] != nullptr &&
               state_->dev_flush_gdn_slots != nullptr &&
               state_->dev_flush_gdn_accepted != nullptr) {
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        const auto n_slots = static_cast<std::size_t>(pending.batch_bucket_slots);
        std::memcpy(state_->host_flush_gdn_slots_pinned, pending.batch_slots.data(),
                    n_slots * sizeof(kernels::SlotInput));
        std::memcpy(state_->host_flush_gdn_accepted_pinned, pending.batch_accepted.data(),
                    n_slots * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_slots, state_->host_flush_gdn_slots_pinned,
                                   n_slots * sizeof(kernels::SlotInput), cudaMemcpyHostToDevice,
                                   s));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_accepted,
                                   state_->host_flush_gdn_accepted_pinned,
                                   n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        const kernels::SlotTreeCommit* flush_commits_dev = nullptr;
        if (pending.batch_has_trees && state_->dev_flush_gdn_commits != nullptr &&
            state_->host_flush_gdn_commits_pinned != nullptr) {
            std::memcpy(state_->host_flush_gdn_commits_pinned, pending.batch_commits.data(),
                        n_slots * sizeof(kernels::SlotTreeCommit));
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_flush_gdn_commits, state_->host_flush_gdn_commits_pinned,
                n_slots * sizeof(kernels::SlotTreeCommit), cudaMemcpyHostToDevice, s));
            flush_commits_dev = state_->dev_flush_gdn_commits;
        }
        if (state_->ev_flush_gdn_h2d_done) {
            state_->ev_flush_gdn_h2d_done.record(s);
            state_->flush_gdn_h2d_in_flight = true;
        }
        const kernels::gdn::Shape shape =
            make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, pending.head_map,
                           std::max(1, pending.batch_active_count), l2_persist_on);
        kernels::gdn::commit_all_layers_slots(shape, state_->dev_gdn_commit_descs[bu],
                                              state_->num_gdn, state_->dev_flush_gdn_slots,
                                              state_->dev_flush_gdn_accepted,
                                              pending.batch_bucket_slots, s, flush_commits_dev);
        if (bank == 1) {
            const std::size_t conv_b =
                static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
            for (int b = 0; b < pending.batch_bucket_slots; ++b) {
                const int32_t sid = pending.batch_slots[static_cast<std::size_t>(b)].slot_id;
                if (sid < 0) continue;
                const std::size_t off =
                    static_cast<std::size_t>(sid) *
                    static_cast<std::size_t>(state_->gdn_conv_slot_stride);
                for (int g = 0; g < state_->num_gdn; ++g) {
                    const auto gi = static_cast<std::size_t>(g);
                    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi] + off,
                                               state_->gdn_conv[1][gi] + off, conv_b,
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
        }
    }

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

void Qwen4Runtime::allocate_batch_state(const PoolConfig& cfg) {
    (void)cfg;
    const int slots = std::max(1, state_->max_slots);
    const int total_slots = slots + std::max(0, state_->checkpoint_slots);
    const int raw_max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int max_rows = std::max(
        raw_max_rows,
        static_cast<int>(pick_step_row_bucket(raw_max_rows, cfg_.facts.vram_bytes)));
    const int pages_per_slot = std::max(1, state_->max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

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
        state_->dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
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
        CUDA_CHECK(cudaMemsetAsync(state_->dev_block_tables, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
    }

    {
        int ring_cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        if (state_->max_ctx > 0) ring_cap = std::min(ring_cap, state_->max_ctx);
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
        for (std::size_t i = 0; i < state_->block_table_h2d_done.size(); ++i) {
            if (state_->block_table_h2d_in_flight[i]) {
                cuda::sync_stage(state_->block_table_h2d_done[i]);
                state_->block_table_h2d_in_flight[i] = false;
            }
        }
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        state_->prefill_tok_ring_slot = 0;
        state_->block_table_ring_slot = 0;
        state_->block_table_ring_cap = pages_per_slot;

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
        const std::size_t flush_slots_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput);
        const std::size_t flush_acc_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t);
        const std::size_t flush_commits_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit);
        const std::size_t batch_trees_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec);
        const std::size_t ho_flush_slots = model::bump_offset(hb, flush_slots_b, k_align);
        const std::size_t ho_flush_acc = model::bump_offset(hb, flush_acc_b, k_align);
        const std::size_t ho_flush_commits = model::bump_offset(hb, flush_commits_b, k_align);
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
        const std::size_t block_table_bytes =
            static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t);
        const std::size_t ho_bt0 = model::bump_offset(hb, block_table_bytes, k_align);
        const std::size_t ho_bt1 = model::bump_offset(hb, block_table_bytes, k_align);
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
        state_->host_flush_gdn_commits_pinned =
            reinterpret_cast<kernels::SlotTreeCommit*>(hbase + ho_flush_commits);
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
        state_->host_block_table_pinned[0] = reinterpret_cast<int32_t*>(hbase + ho_bt0);
        state_->host_block_table_pinned[1] = reinterpret_cast<int32_t*>(hbase + ho_bt1);
    }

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

    state_->host_slot_pages.assign(static_cast<std::size_t>(slots), {});
    state_->host_slot_ple_prev.assign(static_cast<std::size_t>(total_slots), {});
    for (auto& p : state_->host_slot_ple_prev) p.fill(-1);
    state_->host_slot_pos.assign(static_cast<std::size_t>(total_slots), 0);
    state_->rope_pos_delta.fill(0);

    state_->batch_sampler.init(model_.vocab_size, slots, max_rows, stream_.get(), 0.0f, max_rows,
                               k_graph_top_k);
}

void Qwen4Runtime::init_batch_pool(const PoolConfig& cfg) {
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
    state_->max_slots = cfg.max_slots;
    state_->checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->max_kv_pages = bounds.reserved_kv_pages;
    state_->max_pages_per_slot = bounds.reserved_kv_pages;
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
    state_->mapped_kv_pages = math::ceil_div(state_->mapped_ctx, kernels::attn::k_kv_page_tokens);
    state_->batch_pool_initialized = true;
}

int Qwen4Runtime::grow_kv_pages(int target_pages, int min_target_pages) {
    const int clamped = std::clamp(target_pages, 1, std::max(1, state_->max_kv_pages));
    const int target_tokens = clamped * kernels::attn::k_kv_page_tokens;
    const int min_tokens =
        min_target_pages > 0
            ? std::clamp(min_target_pages, 1, clamped) * kernels::attn::k_kv_page_tokens
            : 0;
    if (target_tokens > state_->mapped_ctx) {
        grow_kv_mapped(target_tokens, min_tokens);
    }
    state_->mapped_kv_pages = math::ceil_div(state_->mapped_ctx, kernels::attn::k_kv_page_tokens);
    return state_->mapped_kv_pages;
}

int Qwen4Runtime::shrink_kv_pages(int target_pages, bool release_to_driver) {
    const int min_pages = math::ceil_div(state_->init_mapped_ctx, kernels::attn::k_kv_page_tokens);
    const int clamped = std::clamp(target_pages, min_pages, std::max(1, state_->max_kv_pages));
    const int target_tokens = clamped * kernels::attn::k_kv_page_tokens;
    if (target_tokens < state_->mapped_ctx ||
        (target_tokens == state_->mapped_ctx &&
         (elastic_cache_state().is_degraded() || release_to_driver))) {
        shrink_kv_mapped(target_tokens, release_to_driver);
    }
    state_->mapped_kv_pages = math::ceil_div(state_->mapped_ctx, kernels::attn::k_kv_page_tokens);
    return state_->mapped_kv_pages;
}

void Qwen4Runtime::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots, "qwen4::reset_slot: invalid slot");
    sync_pending_draft_prompt();
    Stream s = stream_.get();
    flush_pending_gdn_if_needed(s);
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            CUDA_CHECK(cudaMemsetAsync(
                state_->gdn_conv[bu][gi] + static_cast<std::size_t>(slot_id) *
                                               static_cast<std::size_t>(state_->gdn_conv_slot_stride),
                0, static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float), s));
        }
    }
    if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            state_->gdn_rec_base + static_cast<std::size_t>(slot_id) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            0, static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float), s));
    }
    if (state_->has_ple && state_->ple_conv != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(
            state_->ple_conv + static_cast<std::size_t>(slot_id) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            0, static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float), s));
    }
    for (int f = 0; f < state_->num_full; ++f) {
        if (state_->qsa_k_tail[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(slot_id) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                0, static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float), s));
        }
        if (state_->kv_k_sink[f] != nullptr && state_->sink_slot_stride > 0) {
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_k_sink[f], slot_id,
                                                   state_->sink_slot_stride),
                                       0, static_cast<std::size_t>(state_->sink_slot_stride), s));
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_v_sink[f], slot_id,
                                                   state_->sink_slot_stride),
                                       0, static_cast<std::size_t>(state_->sink_slot_stride), s));
        }
        if (state_->kv_k_win[f] != nullptr && state_->win_slot_stride > 0) {
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_k_win[f], slot_id,
                                                   state_->win_slot_stride),
                                       0, static_cast<std::size_t>(state_->win_slot_stride), s));
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_v_win[f], slot_id,
                                                   state_->win_slot_stride),
                                       0, static_cast<std::size_t>(state_->win_slot_stride), s));
        }
    }
    if (state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.reset_slot(slot_id, s);
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pages.size()) {
        state_->host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_ple_prev.size()) {
        state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)].fill(-1);
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pos.size()) {
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = 0;
    }
    state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] = 0;
}

void Qwen4Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= state_->max_pages_per_slot,
                 "qwen4::set_slot_pages: page_ids exceeds max_pages_per_slot");
    state_->host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(),
                                                                      page_ids.end());
    if (!page_ids.empty() && state_->dev_block_tables != nullptr) {
        int32_t* const dst = state_->dev_block_tables +
                             static_cast<std::size_t>(slot_id) *
                                 static_cast<std::size_t>(state_->max_pages_per_slot);
        const std::size_t bytes = page_ids.size() * sizeof(int32_t);
        const Stream stream = stream_.get();
        if (static_cast<int>(page_ids.size()) <= state_->block_table_ring_cap &&
            state_->host_block_table_pinned[0] != nullptr &&
            state_->host_block_table_pinned[1] != nullptr) {
            const auto idx = static_cast<std::size_t>(state_->block_table_ring_slot);
            state_->block_table_ring_slot ^= 1;
            if (state_->block_table_h2d_in_flight[idx]) {
                cuda::sync_stage(state_->block_table_h2d_done[idx]);
                state_->block_table_h2d_in_flight[idx] = false;
            }
            int32_t* const staged = state_->host_block_table_pinned[idx];
            std::memcpy(staged, page_ids.data(), bytes);
            CUDA_CHECK(cudaMemcpyAsync(dst, staged, bytes, cudaMemcpyHostToDevice, stream));
            state_->block_table_h2d_done[idx].record(stream);
            state_->block_table_h2d_in_flight[idx] = true;
        } else {
            perf::state().note("pageable_h2d",
                               "qwen4::set_slot_pages: block table upload fell back to pageable H2D");
            CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), bytes, cudaMemcpyHostToDevice, stream));
        }
    }
}

void Qwen4Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                      std::span<const int32_t> history_tokens) {
    if (!state_->batch_sampler.is_initialized()) return;
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Qwen4Runtime::set_slot_lora(int32_t slot_id, int32_t lora) {
    SEPPIA_CHECK(lora >= k_no_lora && lora < static_cast<int32_t>(weights_->loras.count),
                 "qwen4::set_slot_lora: unknown adapter");
    state_->slot_loras.at(static_cast<std::size_t>(slot_id)) = lora;
}

void Qwen4Runtime::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
    const int dst = resolve_phys_slot(*state_, dst_ref);
    const int src = resolve_phys_slot(*state_, src_ref);
    if (dst == src) return;
    Stream s = stream_.get();
    flush_pending_gdn_if_needed(s);
    const std::size_t conv_b =
        static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* src_ptr = state_->gdn_conv[0][gi] +
                               static_cast<std::size_t>(src) *
                                   static_cast<std::size_t>(state_->gdn_conv_slot_stride);
        for (int bank = 0; bank < 2; ++bank) {
            float* dst_ptr = state_->gdn_conv[static_cast<std::size_t>(bank)][gi] +
                             static_cast<std::size_t>(dst) *
                                 static_cast<std::size_t>(state_->gdn_conv_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_ptr, conv_b, cudaMemcpyDeviceToDevice, s));
        }
    }
    if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
        const std::size_t rec_b =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->gdn_rec_base + static_cast<std::size_t>(dst) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            state_->gdn_rec_base + static_cast<std::size_t>(src) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            rec_b, cudaMemcpyDeviceToDevice, s));
    }
    if (state_->has_ple && state_->ple_conv != nullptr) {
        const std::size_t ple_b =
            static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->ple_conv + static_cast<std::size_t>(dst) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            state_->ple_conv + static_cast<std::size_t>(src) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            ple_b, cudaMemcpyDeviceToDevice, s));
    }
    for (int f = 0; f < state_->num_full; ++f) {
        if (state_->qsa_k_tail[f] != nullptr) {
            const std::size_t tail_b =
                static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(dst) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(src) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                tail_b, cudaMemcpyDeviceToDevice, s));
        }
        if (state_->kv_k_sink[f] != nullptr && state_->sink_slot_stride > 0) {
            const auto sb = static_cast<std::size_t>(state_->sink_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_k_sink[f], dst, state_->sink_slot_stride),
                                       byte_offset_const(state_->kv_k_sink[f], src,
                                                         state_->sink_slot_stride),
                                       sb, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_v_sink[f], dst, state_->sink_slot_stride),
                                       byte_offset_const(state_->kv_v_sink[f], src,
                                                         state_->sink_slot_stride),
                                       sb, cudaMemcpyDeviceToDevice, s));
        }
        if (state_->kv_k_win[f] != nullptr && state_->win_slot_stride > 0) {
            const auto wb = static_cast<std::size_t>(state_->win_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_k_win[f], dst, state_->win_slot_stride),
                                       byte_offset_const(state_->kv_k_win[f], src,
                                                         state_->win_slot_stride),
                                       wb, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_v_win[f], dst, state_->win_slot_stride),
                                       byte_offset_const(state_->kv_v_win[f], src,
                                                         state_->win_slot_stride),
                                       wb, cudaMemcpyDeviceToDevice, s));
        }
    }
    state_->host_slot_ple_prev[static_cast<std::size_t>(dst)] =
        state_->host_slot_ple_prev[static_cast<std::size_t>(src)];
    state_->host_slot_pos[static_cast<std::size_t>(dst)] =
        state_->host_slot_pos[static_cast<std::size_t>(src)];
    state_->rope_pos_delta[static_cast<std::size_t>(dst)] =
        state_->rope_pos_delta[static_cast<std::size_t>(src)];
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

void Qwen4Runtime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                 std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "qwen4::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    const KvLayerBytes pb =
        single_layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    Stream s = stream_.get();
    const bool kv_res = state_->kv_resident.is_active();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < state_->mapped_kv_pages && src_pid >= 0 &&
                         src_pid < state_->mapped_kv_pages,
                     "qwen4::copy_kv_pages: page_id out of range");
    }
    if (kv_res) {
        state_->kv_resident.copy_pages(dst_pages, src_pages, s);
    }
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < state_->num_full; ++f) {
            if (!kv_res) {
                if (pb.k > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(state_->kv_k[f]) + du * pb.k,
                        static_cast<const std::byte*>(state_->kv_k[f]) + su * pb.k, pb.k,
                        cudaMemcpyDeviceToDevice, s));
                }
                if (pb.v > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(state_->kv_v[f]) + du * pb.v,
                        static_cast<const std::byte*>(state_->kv_v[f]) + su * pb.v, pb.v,
                        cudaMemcpyDeviceToDevice, s));
                }
                if (pb.aux > 0 && state_->kv_aux[f] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(state_->kv_aux[f]) + du * pb.aux,
                        static_cast<const std::byte*>(state_->kv_aux[f]) + su * pb.aux, pb.aux,
                        cudaMemcpyDeviceToDevice, s));
                }
            }
            if (pb.pool > 0 && state_->qsa_k_pool[f] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(state_->qsa_k_pool[f] + du * pb.pool,
                                           state_->qsa_k_pool[f] + su * pb.pool, pb.pool,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

void Qwen4Runtime::invalidate_kv_pages(std::span<const int32_t> page_ids) {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.invalidate_pages(page_ids, stream_.get());
    }
}

std::size_t Qwen4Runtime::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return (state_ && state_->kv_resident.is_active())
               ? state_->kv_resident.host_pages_bytes(page_ids)
               : 0;
}

void Qwen4Runtime::pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                      std::size_t len_bytes, std::byte* dst) const {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.pack_host_pages(page_ids, offset_bytes, len_bytes, dst);
    }
}

void Qwen4Runtime::unpack_host_kv_pages(std::span<const int32_t> page_ids,
                                        std::size_t offset_bytes, std::size_t len_bytes,
                                        const std::byte* src) {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.unpack_host_pages(page_ids, offset_bytes, len_bytes, src,
                                              stream_.get());
    }
}

KvResidentRuntimeStats Qwen4Runtime::kv_resident_stats() const noexcept {
    if (!state_ || !state_->kv_resident.is_active()) return {};
    const model::KvResidentStats st = state_->kv_resident.cached_stats();
    return KvResidentRuntimeStats{
        .is_active = st.is_active,
        .resident_pages = st.resident_pages,
        .hits = st.hits,
        .misses = st.misses,
        .hit_pct = st.hit_pct,
    };
}

void Qwen4Runtime::recover() {
    sync_pending_draft_prompt();
    drain_ple_staging();
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->recover(stream_.get());
    }
}

SlotSampleResult Qwen4Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                  const uint32_t* bitmask_host,
                                                  int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::sample_slot_logits: slot_id out of range");
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    wait_step_in_consumed();
    const float* logits_ptr =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(model_.vocab_size))
            : state_->dev_logits;
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr, model_.vocab_size,
                                                      sampling, bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

SlotSampleResult Qwen4Runtime::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                                 int64_t logits_stride_elems, int row_idx,
                                                 const SlotSampling& sampling,
                                                 const uint32_t* bitmask_host,
                                                 int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::sample_logits_row: slot_id out of range");
    const float* base = logits_dev != nullptr ? logits_dev : state_->dev_batch_logits;
    const int64_t stride =
        logits_stride_elems > 0 ? logits_stride_elems : static_cast<int64_t>(model_.vocab_size);
    SEPPIA_CHECK(base != nullptr && row_idx >= 0, "qwen4::sample_logits_row: invalid logits");
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    wait_step_in_consumed();
    const float* logits_ptr =
        base + static_cast<std::size_t>(row_idx) * static_cast<std::size_t>(stride);
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr,
                                                      static_cast<int>(stride), sampling,
                                                      bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

void Qwen4Runtime::prepare_page_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_gdn_if_needed(stream);
    }
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.drain_d2h_host();
        cuda::sync_download(stream);
    }
}

bool Qwen4Runtime::describe_page_segments(std::span<const int32_t> page_ids,
                                          std::optional<SlotRef> state_slot,
                                          cuda::PackPlan& plan) const {
    const State& st = *state_;
    const KvLayerBytes pb =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    plan.clear();
    plan.segments.reserve(static_cast<std::size_t>(st.num_full) * 4u + 64u);
    const bool kv_res = st.kv_resident.is_active();
    for (int f = 0; f < st.num_full; ++f) {
        if (!kv_res) {
            if (pb.k > 0) {
                cuda::append_coalesced_plane_segments(plan, st.kv_k[f], pb.k, page_ids,
                                                      st.mapped_kv_pages);
            }
            if (pb.v > 0) {
                cuda::append_coalesced_plane_segments(plan, st.kv_v[f], pb.v, page_ids,
                                                      st.mapped_kv_pages);
            }
            if (pb.aux > 0 && st.kv_aux[f] != nullptr) {
                cuda::append_coalesced_plane_segments(plan, st.kv_aux[f], pb.aux, page_ids,
                                                      st.mapped_kv_pages);
            }
        }
        if (pb.pool > 0) {
            cuda::append_coalesced_plane_segments(plan, st.qsa_k_pool[f], pb.pool, page_ids,
                                                  st.mapped_kv_pages);
        }
    }
    if (state_slot.has_value()) {
        const int slot = resolve_phys_slot(st, *state_slot);
        for (int g = 0; g < st.num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            const std::size_t cb = static_cast<std::size_t>(st.gdn_conv_slot_stride) * sizeof(float);
            plan.push(st.gdn_conv[0][gi] + static_cast<std::size_t>(slot) *
                                               static_cast<std::size_t>(st.gdn_conv_slot_stride),
                      cb);
        }
        if (st.gdn_rec_base != nullptr && st.gdn_rec_slot_stride > 0) {
            const std::size_t rb = static_cast<std::size_t>(st.gdn_rec_slot_stride) * sizeof(float);
            plan.push(st.gdn_rec_base + static_cast<std::size_t>(slot) *
                                            static_cast<std::size_t>(st.gdn_rec_slot_stride),
                      rb);
        }
        if (st.has_ple && st.ple_conv != nullptr) {
            const std::size_t plb =
                static_cast<std::size_t>(st.ple_conv_slot_stride) * sizeof(float);
            plan.push(st.ple_conv + static_cast<std::size_t>(slot) *
                                        static_cast<std::size_t>(st.ple_conv_slot_stride),
                      plb);
        }
        for (int f = 0; f < st.num_full; ++f) {
            const std::size_t tb =
                static_cast<std::size_t>(st.qsa_tail_slot_stride) * sizeof(float);
            plan.push(st.qsa_k_tail[f] + static_cast<std::size_t>(slot) *
                                             static_cast<std::size_t>(st.qsa_tail_slot_stride),
                      tb);
            if (st.sink_slot_stride > 0 && st.kv_k_sink[f] != nullptr) {
                const auto sb = static_cast<std::size_t>(st.sink_slot_stride);
                plan.push(byte_offset(st.kv_k_sink[f], slot, st.sink_slot_stride), sb);
                plan.push(byte_offset(st.kv_v_sink[f], slot, st.sink_slot_stride), sb);
            }
            if (st.win_slot_stride > 0 && st.kv_k_win[f] != nullptr) {
                const auto wb = static_cast<std::size_t>(st.win_slot_stride);
                plan.push(byte_offset(st.kv_k_win[f], slot, st.win_slot_stride), wb);
                plan.push(byte_offset(st.kv_v_win[f], slot, st.win_slot_stride), wb);
            }
        }
    }
    return true;
}

void Qwen4Runtime::finalize_page_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    if (!state_slot.has_value()) return;
    Stream s = stream != nullptr ? stream : stream_.get();
    const int slot = resolve_phys_slot(*state_, *state_slot);
    const std::size_t cb = static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const std::size_t off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(state_->gdn_conv_slot_stride);
        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[1][gi] + off, state_->gdn_conv[0][gi] + off,
                                   cb, cudaMemcpyDeviceToDevice, s));
    }
}

namespace {
constexpr int32_t k_qwen4_slot_meta_magic = 0x51344D01;
}

std::vector<int32_t> Qwen4Runtime::pack_slot_metadata(SlotRef state_slot) const {
    const int slot = resolve_phys_slot(*state_, state_slot);
    const uint64_t delta_bits =
        static_cast<uint64_t>(state_->rope_pos_delta[static_cast<std::size_t>(slot)]);
    std::vector<int32_t> out;
    out.reserve(4u + k_max_ple_ngram);
    out.push_back(k_qwen4_slot_meta_magic);
    out.push_back(static_cast<int32_t>(delta_bits & 0xFFFFFFFFULL));
    out.push_back(static_cast<int32_t>((delta_bits >> 32) & 0xFFFFFFFFULL));
    const bool has_ple_prev = static_cast<std::size_t>(slot) < state_->host_slot_ple_prev.size();
    const std::size_t ple_count =
        has_ple_prev ? state_->host_slot_ple_prev[static_cast<std::size_t>(slot)].size() : 0u;
    out.push_back(static_cast<int32_t>(ple_count));
    if (ple_count > 0) {
        const auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(slot)];
        out.insert(out.end(), prev.begin(), prev.end());
    }
    return out;
}

void Qwen4Runtime::unpack_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    if (metadata.size() < 4u || metadata[0] != k_qwen4_slot_meta_magic) return;
    const int slot = resolve_phys_slot(*state_, state_slot);
    const uint64_t lo = static_cast<uint32_t>(metadata[1]);
    const uint64_t hi = static_cast<uint32_t>(metadata[2]);
    state_->rope_pos_delta[static_cast<std::size_t>(slot)] =
        static_cast<int64_t>(lo | (hi << 32));
    const int32_t ple_count = metadata[3];
    if (ple_count > 0 && static_cast<std::size_t>(slot) < state_->host_slot_ple_prev.size()) {
        auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(slot)];
        if (static_cast<std::size_t>(ple_count) <= prev.size() &&
            metadata.size() >= 4u + static_cast<std::size_t>(ple_count)) {
            prev.fill(-1);
            for (int32_t i = 0; i < ple_count; ++i) {
                prev[static_cast<std::size_t>(i)] = metadata[4u + static_cast<std::size_t>(i)];
            }
        }
    }
}

std::size_t Qwen4Runtime::vision_encode_scratch_bytes(
    std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

}  // namespace seppia::models::qwen4
