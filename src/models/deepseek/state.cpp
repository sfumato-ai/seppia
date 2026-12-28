#include "models/deepseek/state.h"

#include "mem/admission.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/dense/dense.h"
#include "models/common/model.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

namespace seppia::models::deepseek {
namespace {

seppia::kernels::attn::mla::LatentKvFormat resolve_kv_fmt(kv::Format req, bool& noted) {
    if (req == kv::Format::bf16) return seppia::kernels::attn::mla::LatentKvFormat::fp16;
    if (req != kv::Format::fp8 && req != kv::Format::fp4 && !noted) {
        perf::state().note("kv_format_fallback", "unsupported KV preset clamped to fp8_fp4");
        noted = true;
    }
    return seppia::kernels::attn::mla::LatentKvFormat::fp8_fp4;
}

std::vector<models::KvVmmPlane> build_vmm_planes(std::vector<KvSourceCache>& kv_sources,
                                                bool kv_res) {
    std::vector<models::KvVmmPlane> planes;
    planes.reserve(kv_sources.size() * (kv_res ? 1u : 2u));
    for (auto& src : kv_sources) {
        if (!kv_res) {
            planes.push_back(models::KvVmmPlane{
                .heap = &src.compressed_kv_heap,
                .base = src.compressed_kv_heap.base(),
                .page_stride_bytes = src.comp_page_stride_bytes,
            });
        }
        planes.push_back(models::KvVmmPlane{
            .heap = &src.indexer_k_heap,
            .base = src.indexer_k_heap.base(),
            .page_stride_bytes = src.idx_page_stride_bytes,
        });
    }
    return planes;
}

}  // namespace

RuntimeState::RuntimeState(const ModelConfig& c, const Schedule& sched, kv::Format req_fmt,
                           const RuntimeStateConfig& sc, Stream main_st)
    : cfg(c),
      schedule(sched),
      page_tokens(sched.page_tokens()),
      max_ctx(sc.max_ctx_tokens),
      max_batch(std::max(1, sc.max_batch)),
      max_slots(std::max(1, sc.max_slots)),
      checkpoint_slots(std::max(0, sc.checkpoint_slots)),
      max_kv_pages(std::max(1, sc.max_kv_pages)),
      init_mapped_pages(std::clamp(sc.init_mapped_pages, 1, std::max(1, sc.max_kv_pages))),
      max_pages_per_slot(std::max(1, sc.max_kv_pages)),
      step_rows_cap(std::max(std::max(1, sc.max_batch), std::max(1, sc.max_slots))),
      prefill_chunk_tokens(resolve_prefill_chunk_tokens(sc.prefill_chunk_tokens)),
      ring_slots(resolve_window_ring_slots(
          resolve_prefill_chunk_tokens(sc.prefill_chunk_tokens))),
      scratch(sc.scratch_bytes),
      main_stream(main_st) {
    kv_fmt = resolve_kv_fmt(req_fmt, kv_fallback_noted);
    SEPPIA_CHECK(max_ctx > 0 && page_tokens > 0 && prefill_chunk_tokens > 0,
                 "deepseek::RuntimeState: invalid dims");

    side_stream = cuda::OwnedStream::create();
    side_q8_workspace = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(side_q8_workspace.data(), side_q8_workspace.bytes(),
                                      main_stream);
    fork_ev = cuda::Event::create();
    join_ev = cuda::Event::create();
    shared_fork_ev = cuda::Event::create();
    engram_copy_stream = cuda::OwnedStream::create();
    engram_ready_ev[0] = cuda::Event::create();
    engram_ready_ev[1] = cuda::Event::create();
    engram_consumed_ev[0] = cuda::Event::create();
    engram_consumed_ev[1] = cuda::Event::create();
    engram_consumed_armed.fill(false);

    const int tot_slots = total_slots();
    const std::size_t win_row_b = seppia::kernels::attn::mla::window_row_bytes(kv_fmt);
    window_slot_stride_bytes = math::align_up(static_cast<std::size_t>(ring_slots) * win_row_b,
                                              std::size_t{256});
    const std::size_t win_layer_bytes = static_cast<std::size_t>(tot_slots) * window_slot_stride_bytes;
    window_rings.resize(static_cast<std::size_t>(cfg.num_layers));
    for (auto& buf : window_rings) {
        buf = cuda::DeviceBuffer(win_layer_bytes);
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0, win_layer_bytes, main_stream));
    }
    draft_win_backup = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                          static_cast<std::size_t>(cfg.num_layers) *
                                          static_cast<std::size_t>(max_batch) * win_row_b);
    draft_ckpts.resize(static_cast<std::size_t>(max_slots));

    const bool use_kv_res = sc.resident_pages > 0 && schedule.num_kv_sources() > 0;
    const std::size_t comp_rbytes = seppia::kernels::attn::mla::compressed_row_bytes(kv_fmt);
    const std::size_t idx_rbytes = seppia::kernels::attn::sparse_indexer::row_bytes(kv_fmt);
    std::vector<models::KvResidentPlaneSpec> res_planes;
    int max_comp_any = 1;
    int min_ratio = 0;

    for (int l = 0; l < cfg.num_layers; ++l) {
        if (!schedule.is_kv_source(l)) continue;
        KvSourceCache src{};
        src.layer_id = l;
        src.ratio = std::max(1, schedule.compress_ratio_of(l));
        SEPPIA_CHECK((page_tokens % src.ratio) == 0,
                     "deepseek::RuntimeState: compress_ratio must divide page_tokens");
        src.rows_per_page = page_tokens / src.ratio;
        src.max_comp_rows = max_kv_pages * src.rows_per_page;
        src.comp_page_stride_bytes = static_cast<std::size_t>(src.rows_per_page) * comp_rbytes;
        src.idx_page_stride_bytes = static_cast<std::size_t>(src.rows_per_page) * idx_rbytes;
        max_comp_any = std::max(max_comp_any, src.max_comp_rows);
        min_ratio = (min_ratio == 0) ? src.ratio : std::min(min_ratio, src.ratio);

        const std::size_t comp_reserve_bytes =
            use_kv_res ? (static_cast<std::size_t>(sc.resident_pages) * src.comp_page_stride_bytes)
                       : (static_cast<std::size_t>(max_kv_pages) * src.comp_page_stride_bytes);
        const std::size_t idx_reserve_bytes =
            static_cast<std::size_t>(max_kv_pages) * src.idx_page_stride_bytes;
        src.compressed_kv_heap.reserve(comp_reserve_bytes);
        src.indexer_k_heap.reserve(idx_reserve_bytes);
        if (use_kv_res) {
            src.compressed_kv_heap.grow(comp_reserve_bytes, comp_reserve_bytes);
            CUDA_CHECK(cudaMemsetAsync(src.compressed_kv_heap.base(), 0, comp_reserve_bytes,
                                       main_stream));
            res_planes.push_back(models::KvResidentPlaneSpec{
                .k_page_stride_bytes = src.comp_page_stride_bytes,
                .v_page_stride_bytes = 0,
                .aux_page_stride_bytes = 0,
                .sparse_block_tokens = src.ratio,
            });
        }

        src.compress_lens.assign(static_cast<std::size_t>(tot_slots), 0);
        src.state_kv = cuda::DeviceBuffer(static_cast<std::size_t>(tot_slots) *
                                          static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.state_score = cuda::DeviceBuffer(static_cast<std::size_t>(tot_slots) *
                                             static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.state_valid = cuda::DeviceBuffer(static_cast<std::size_t>(tot_slots) * sizeof(int32_t));
        src.scratch_kv = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                            static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.scratch_score = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                               static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.scratch_valid = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) * sizeof(int32_t));
        src.verify_hist_kv = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                                static_cast<std::size_t>(max_batch) *
                                                static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.verify_hist_score = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                                   static_cast<std::size_t>(max_batch) *
                                                   static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.verify_hist_cap = max_batch;
        src.compress_len_dev =
            cuda::DeviceBuffer(static_cast<std::size_t>(tot_slots) * sizeof(int32_t));
        src.post_compress_len_dev =
            cuda::DeviceBuffer(static_cast<std::size_t>(tot_slots) * sizeof(int32_t));
        src.comp_pos_i64_dev =
            cuda::DeviceBuffer(static_cast<std::size_t>(step_rows_cap) * sizeof(int64_t));
        kv_sources.push_back(std::move(src));
    }

    if (use_kv_res) {
        const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
        const int stage_pages = std::max(
            math::ceil_div(prefill_chunk_tokens, page_tokens) + 2,
            math::ceil_div(idx_topk * std::max(1, min_ratio), page_tokens) + 2);
        kv_resident = std::make_unique<models::KvResident>();
        kv_resident->init(
            models::KvResidentConfig{
                .num_layers = static_cast<int>(kv_sources.size()),
                .max_pages = max_kv_pages,
                .resident_pages = sc.resident_pages,
                .initial_pages = init_mapped_pages,
                .max_active_slots = max_slots,
                .page_tokens = page_tokens,
                .sparse_block_tokens = std::max(1, min_ratio),
                .max_selected_blocks_per_row = idx_topk,
                .max_step_rows = step_rows_cap,
                .prefill_stage_pages = stage_pages,
                .planes = res_planes,
                .headroom_bytes = vram::k_min_host_headroom_bytes,
            },
            main_stream);
    }

    if (!kv_sources.empty()) {
        const int mapped = grow_kv_pages(init_mapped_pages, 1, sc.vram_floor_bytes,
                                         sc.retry_vram_floor_bytes, sc.is_wddm, nullptr, nullptr,
                                         main_stream);
        SEPPIA_CHECK(mapped >= 1, "deepseek::RuntimeState: failed to map initial VMM KV pages");
    } else {
        mapped_kv_pages = init_mapped_pages;
    }

    const int chunk_cap = std::max(step_rows_cap, prefill_chunk_tokens);
    const int block_sz =
        cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;
    l20_block_mask_stride = std::max(1, (max_comp_any + block_sz - 1) / block_sz);
    l20_block_mask_dev = cuda::DeviceBuffer(static_cast<std::size_t>(chunk_cap) *
                                            static_cast<std::size_t>(l20_block_mask_stride));
    CUDA_CHECK(cudaMemsetAsync(l20_block_mask_dev.data(), 1, l20_block_mask_dev.bytes(),
                               main_stream));

    const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    carry_x_dev = cuda::DeviceBuffer(static_cast<std::size_t>(step_rows_cap) *
                                     static_cast<std::size_t>(hc) *
                                     static_cast<std::size_t>(cfg.hidden) * sizeof(uint16_t));
    carry_pre_dev = cuda::DeviceBuffer(static_cast<std::size_t>(step_rows_cap) *
                                       static_cast<std::size_t>(hc) * sizeof(float));

    const std::size_t nvme_idx_elems = static_cast<std::size_t>(chunk_cap) *
                                       static_cast<std::size_t>(std::max(1, cfg.top_k));
    const std::size_t nvme_idx_bytes = nvme_idx_elems * sizeof(int32_t);
    nvme_slot_idx_dev = cuda::DeviceBuffer(nvme_idx_bytes);
    if (auto p = cuda::try_pin(nvme_idx_bytes); p.has_value()) {
        host_top_idx_pinned = std::move(*p);
    }
    if (auto p = cuda::try_pin(nvme_idx_bytes); p.has_value()) {
        host_slot_idx_pinned = std::move(*p);
    }

    block_tables_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_slots) *
                                          static_cast<std::size_t>(max_pages_per_slot) *
                                          sizeof(int32_t));
    CUDA_CHECK(cudaMemsetAsync(block_tables_dev.data(), 0, block_tables_dev.bytes(), main_stream));
    step_io.allocate();
    step_in_dev = cuda::DeviceBuffer(sizeof(StepIn));
    CUDA_CHECK(cudaMemsetAsync(step_in_dev.data(), 0, step_in_dev.bytes(), main_stream));
    step_out_dev = cuda::DeviceBuffer(sizeof(StepOut));
    CUDA_CHECK(cudaMemsetAsync(step_out_dev.data(), 0, step_out_dev.bytes(), main_stream));

    engram_stages.resize(schedule.engram_layer_ids.size());
    taps_dev = cuda::DeviceBuffer(static_cast<std::size_t>(step_rows_cap) * 3u *
                                  static_cast<std::size_t>(cfg.hidden) * sizeof(uint16_t));
    logits_dev = cuda::DeviceBuffer(static_cast<std::size_t>(step_rows_cap) *
                                    static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));
    ckpt_logits_dev = cuda::DeviceBuffer(static_cast<std::size_t>(std::max(1, checkpoint_slots)) *
                                         static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));

    slots.init(max_slots, checkpoint_slots, max_pages_per_slot,
               static_cast<int32_t*>(block_tables_dev.data()));
    slot_recent_tokens.resize(static_cast<std::size_t>(tot_slots));

    reset(main_stream);
}

RuntimeState::~RuntimeState() noexcept {
    engram_worker.close();
    slots.drain_uploads();
    if (kv_resident) kv_resident->release();
    if (main_stream != nullptr) cuda::drain_teardown(main_stream);
    if (side_stream.get() != nullptr) cuda::drain_teardown(side_stream.get());
    if (engram_copy_stream.get() != nullptr) cuda::drain_teardown(engram_copy_stream.get());
}

void* RuntimeState::window_ring_ptr(int layer, int phys_slot) const noexcept {
    if (layer < 0 || static_cast<std::size_t>(layer) >= window_rings.size() || phys_slot < 0) {
        return nullptr;
    }
    return static_cast<std::byte*>(window_rings[static_cast<std::size_t>(layer)].data()) +
           static_cast<std::size_t>(phys_slot) * window_slot_stride_bytes;
}

const int32_t* RuntimeState::slot_block_table_dev(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots || block_tables_dev.data() == nullptr) return nullptr;
    return static_cast<const int32_t*>(block_tables_dev.data()) +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(max_pages_per_slot);
}

bool RuntimeState::slot_has_pages(int slot_id) const noexcept {
    return slot_id >= 0 && static_cast<std::size_t>(slot_id) < slots.host_slot_pages.size() &&
           !slots.host_slot_pages[static_cast<std::size_t>(slot_id)].empty();
}

void RuntimeState::reserve_engram_stages(std::span<const std::size_t> row_bytes_per_table) {
    const std::size_t n = std::min(engram_stages.size(), row_bytes_per_table.size());
    const std::size_t min_tokens = static_cast<std::size_t>(std::max(step_rows_cap, prefill_chunk_tokens));
    for (std::size_t i = 0; i < n; ++i) {
        if (row_bytes_per_table[i] == 0) continue;
        const std::size_t bytes =
            min_tokens * static_cast<std::size_t>(k_engram_total_heads) * row_bytes_per_table[i];
        engram_stages[i].reserve(bytes);
    }
}

void RuntimeState::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids,
                                  Stream stream) {
    slots.set_slot_pages(slot_id, page_ids, stream);
}

void RuntimeState::set_slot_page(int32_t slot_id, int32_t logical_page, int32_t physical_page,
                                 Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "deepseek::set_slot_page: slot_id out of range");
    SEPPIA_CHECK(logical_page >= 0 && logical_page < max_pages_per_slot,
                 "deepseek::set_slot_page: logical_page out of range");
    SEPPIA_CHECK(physical_page >= 0 && physical_page < mapped_kv_pages,
                 "deepseek::set_slot_page: physical_page out of range");
    auto pages = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), 0);
    }
    pages[static_cast<std::size_t>(logical_page)] = physical_page;
    slots.set_slot_pages(slot_id, pages, stream);
}

void RuntimeState::ensure_default_pages(int32_t slot_id, int needed_tokens, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "deepseek::ensure_default_pages: slot_id out of range");
    const int need_pages = std::clamp(math::ceil_div(std::max(1, needed_tokens), page_tokens), 1,
                                      max_pages_per_slot);
    const auto& cur = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(cur.size()) >= need_pages) return;
    std::vector<int32_t> pages = cur;
    const std::size_t old_n = pages.size();
    pages.resize(static_cast<std::size_t>(need_pages));
    for (std::size_t p = old_n; p < pages.size(); ++p) {
        pages[p] = static_cast<int32_t>(p);
    }
    slots.set_slot_pages(slot_id, pages, stream);
}

void RuntimeState::copy_slot(SlotRef dst_ref, SlotRef src_ref, Stream stream) {
    const int dst = resolve_phys_slot(dst_ref);
    const int src = resolve_phys_slot(src_ref);
    if (dst == src) return;

    for (std::size_t l = 0; l < window_rings.size(); ++l) {
        CUDA_CHECK(cudaMemcpyAsync(window_ring_ptr(static_cast<int>(l), dst),
                                   window_ring_ptr(static_cast<int>(l), src),
                                   window_slot_stride_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    const std::size_t dim_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
    for (auto& kv : kv_sources) {
        const auto du = static_cast<std::size_t>(dst);
        const auto su = static_cast<std::size_t>(src);
        kv.compress_lens[du] = kv.compress_lens[su];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(kv.state_kv.data()) + du * dim_bytes,
                                   static_cast<const std::byte*>(kv.state_kv.data()) + su * dim_bytes,
                                   dim_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(static_cast<std::byte*>(kv.state_score.data()) + du * dim_bytes,
                            static_cast<const std::byte*>(kv.state_score.data()) + su * dim_bytes,
                            dim_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(kv.state_valid.data()) + du,
                                   static_cast<const int32_t*>(kv.state_valid.data()) + su,
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(kv.compress_len_dev.data()) + du,
                                   static_cast<const int32_t*>(kv.compress_len_dev.data()) + su,
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(static_cast<int32_t*>(kv.post_compress_len_dev.data()) + du,
                            static_cast<const int32_t*>(kv.post_compress_len_dev.data()) + su,
                            sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    }

    slots.copy_slot_meta(dst, src);
    slot_recent_tokens[static_cast<std::size_t>(dst)] =
        slot_recent_tokens[static_cast<std::size_t>(src)];

    const std::size_t logits_row_bytes =
        static_cast<std::size_t>(cfg.vocab_size) * sizeof(float);
    if (dst_ref.kind == SlotKind::checkpoint && src_ref.kind == SlotKind::active) {
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::byte*>(ckpt_logits_dev.data()) +
                static_cast<std::size_t>(dst_ref.id) * logits_row_bytes,
            static_cast<const std::byte*>(logits_dev.data()) +
                static_cast<std::size_t>(src_ref.id) * logits_row_bytes,
            logits_row_bytes, cudaMemcpyDeviceToDevice, stream));
    } else if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::checkpoint) {
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::byte*>(logits_dev.data()) +
                static_cast<std::size_t>(dst_ref.id) * logits_row_bytes,
            static_cast<const std::byte*>(ckpt_logits_dev.data()) +
                static_cast<std::size_t>(src_ref.id) * logits_row_bytes,
            logits_row_bytes, cudaMemcpyDeviceToDevice, stream));
    } else if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active) {
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::byte*>(logits_dev.data()) +
                static_cast<std::size_t>(dst_ref.id) * logits_row_bytes,
            static_cast<const std::byte*>(logits_dev.data()) +
                static_cast<std::size_t>(src_ref.id) * logits_row_bytes,
            logits_row_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void RuntimeState::copy_kv_pages(std::span<const int32_t> dst_pages,
                                 std::span<const int32_t> src_pages, Stream stream) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "deepseek::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        SEPPIA_CHECK(dst_pages[i] >= 0 && dst_pages[i] < mapped_kv_pages && src_pages[i] >= 0 &&
                         src_pages[i] < mapped_kv_pages,
                     "deepseek::copy_kv_pages: page_id out of range");
    }
    const bool kv_res = kv_resident_active();
    if (kv_res) {
        kv_resident->copy_pages(dst_pages, src_pages, stream);
    }
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (const auto& src : kv_sources) {
            if (!kv_res && src.comp_page_stride_bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(src.compressed_kv_data()) +
                        du * src.comp_page_stride_bytes,
                    static_cast<const std::byte*>(src.compressed_kv_data()) +
                        su * src.comp_page_stride_bytes,
                    src.comp_page_stride_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            if (src.idx_page_stride_bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(src.indexer_k_data()) + du * src.idx_page_stride_bytes,
                    static_cast<const std::byte*>(src.indexer_k_data()) +
                        su * src.idx_page_stride_bytes,
                    src.idx_page_stride_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

void RuntimeState::save_draft_checkpoint(int slot_id, int start_pos, int count, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "deepseek::save_draft_checkpoint: slot_id out of range");
    SEPPIA_CHECK(count > 0 && count <= max_batch,
                 "deepseek::save_draft_checkpoint: count out of range");
    const auto su = static_cast<std::size_t>(slot_id);
    DraftCheckpoint& ckpt = draft_ckpts[su];
    ckpt.start_pos = start_pos;
    ckpt.saved_count = count;
    ckpt.saved_recent_tokens = slot_recent_tokens[su];
    ckpt.saved_compress_lens.resize(kv_sources.size());
    ckpt.active = true;

    const std::size_t win_row_b = seppia::kernels::attn::mla::window_row_bytes(kv_fmt);
    auto* const bak_slot_base = static_cast<std::byte*>(draft_win_backup.data()) +
                                su * window_rings.size() * static_cast<std::size_t>(max_batch) *
                                    win_row_b;
    for (std::size_t l = 0; l < window_rings.size(); ++l) {
        const auto* ring =
            static_cast<const std::byte*>(window_ring_ptr(static_cast<int>(l), slot_id));
        for (int i = 0; i < count; ++i) {
            const int rslot = (start_pos + i) % ring_slots;
            std::byte* dst =
                bak_slot_base +
                (l * static_cast<std::size_t>(max_batch) + static_cast<std::size_t>(i)) * win_row_b;
            CUDA_CHECK(cudaMemcpyAsync(dst, ring + static_cast<std::size_t>(rslot) * win_row_b,
                                       win_row_b, cudaMemcpyDeviceToDevice, stream));
        }
    }

    const std::size_t dim_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        ckpt.saved_compress_lens[i] = s.compress_lens[su];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(s.scratch_kv.data()) + su * dim_bytes,
                                   static_cast<const std::byte*>(s.state_kv.data()) + su * dim_bytes,
                                   dim_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(static_cast<std::byte*>(s.scratch_score.data()) + su * dim_bytes,
                            static_cast<const std::byte*>(s.state_score.data()) + su * dim_bytes,
                            dim_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(s.scratch_valid.data()) + su,
                                   static_cast<const int32_t*>(s.state_valid.data()) + su,
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    }
}

void RuntimeState::rollback_draft_checkpoint(int slot_id, int start_pos, int total_verified,
                                             int n_accepted, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "deepseek::rollback_draft_checkpoint: slot_id out of range");
    const auto su = static_cast<std::size_t>(slot_id);
    DraftCheckpoint& ckpt = draft_ckpts[su];
    SEPPIA_CHECK(ckpt.active && ckpt.start_pos == start_pos && total_verified <= ckpt.saved_count &&
                     n_accepted >= 0 && n_accepted <= total_verified,
                 "deepseek::rollback_draft_checkpoint: invalid checkpoint state");
    ckpt.active = false;
    if (n_accepted == total_verified) return;

    const std::size_t win_row_b = seppia::kernels::attn::mla::window_row_bytes(kv_fmt);
    const auto* const bak_slot_base =
        static_cast<const std::byte*>(draft_win_backup.data()) +
        su * window_rings.size() * static_cast<std::size_t>(max_batch) * win_row_b;
    for (std::size_t l = 0; l < window_rings.size(); ++l) {
        auto* ring = static_cast<std::byte*>(window_ring_ptr(static_cast<int>(l), slot_id));
        for (int i = n_accepted; i < total_verified; ++i) {
            const int rslot = (start_pos + i) % ring_slots;
            const std::byte* src =
                bak_slot_base +
                (l * static_cast<std::size_t>(max_batch) + static_cast<std::size_t>(i)) * win_row_b;
            CUDA_CHECK(cudaMemcpyAsync(ring + static_cast<std::size_t>(rslot) * win_row_b, src,
                                       win_row_b, cudaMemcpyDeviceToDevice, stream));
        }
    }

    const std::size_t dim_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        const int saved_len = ckpt.saved_compress_lens[i];
        const RollbackCompressResult rb =
            compute_rollback_compress_state(start_pos, saved_len, n_accepted, s.ratio);
        s.compress_lens[su] = rb.compress_len;
        if (rb.state_valid == 0) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<int32_t*>(s.state_valid.data()) + su, 0,
                                       sizeof(int32_t), stream));
        } else if (n_accepted == 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(s.state_kv.data()) + su * dim_bytes,
                static_cast<const std::byte*>(s.scratch_kv.data()) + su * dim_bytes, dim_bytes,
                cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(s.state_score.data()) + su * dim_bytes,
                static_cast<const std::byte*>(s.scratch_score.data()) + su * dim_bytes, dim_bytes,
                cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(s.state_valid.data()) + su,
                                       static_cast<const int32_t*>(s.scratch_valid.data()) + su,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        } else {
            const std::size_t hist_base =
                su * static_cast<std::size_t>(s.verify_hist_cap) *
                static_cast<std::size_t>(cfg.head_dim);
            const std::size_t tok_off =
                hist_base +
                static_cast<std::size_t>(n_accepted - 1) * static_cast<std::size_t>(cfg.head_dim);
            const auto* hk = static_cast<const float*>(s.verify_hist_kv.data()) + tok_off;
            const auto* hs = static_cast<const float*>(s.verify_hist_score.data()) + tok_off;
            static constexpr std::array<int32_t, 5> k_valid_vals{0, 1, 2, 3, 4};
            SEPPIA_CHECK(rb.state_valid >= 0 &&
                             rb.state_valid < static_cast<int>(k_valid_vals.size()),
                         "deepseek::rollback_draft_checkpoint: invalid state_valid");
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(s.state_kv.data()) + su * dim_bytes,
                                       hk, dim_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(
                cudaMemcpyAsync(static_cast<std::byte*>(s.state_score.data()) + su * dim_bytes, hs,
                                dim_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(s.state_valid.data()) + su,
                                       &k_valid_vals[static_cast<std::size_t>(rb.state_valid)],
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(s.compress_len_dev.data()) + su,
                                   &s.compress_lens[su], sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(s.post_compress_len_dev.data()) + su,
                                   &s.compress_lens[su], sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
    }

    slot_recent_tokens[su] = ckpt.saved_recent_tokens;
    slots.host_slot_pos[su] = start_pos + n_accepted;
}

int RuntimeState::grow_kv_pages(int target_pages, int min_target_pages,
                                std::size_t vram_floor_bytes,
                                std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                                models::Model* model, draft::Drafter* drafter, Stream stream) {
    const int clamped = std::clamp(target_pages, 1, max_kv_pages);
    if (kv_sources.empty()) {
        mapped_kv_pages = std::max(mapped_kv_pages, clamped);
        return mapped_kv_pages;
    }
    const bool kv_res = kv_resident_active();
    const bool is_initial = (mapped_kv_pages == 0);
    const int prev_pages = mapped_kv_pages;
    if (!is_initial && clamped <= prev_pages) return mapped_kv_pages;

    std::vector<models::KvVmmPlane> planes = build_vmm_planes(kv_sources, kv_res);
    const std::array<Stream, 2> aux_streams{
        side_stream ? side_stream.get() : nullptr,
        engram_copy_stream ? engram_copy_stream.get() : nullptr,
    };
    const bool any_fallback = std::ranges::any_of(
        planes, [](const models::KvVmmPlane& p) { return p.heap != nullptr && p.heap->is_fallback(); });
    const models::ElasticVmmContext ctx{
        .kv_planes = planes,
        .reservoir = &kv_reservoir,
        .moe_cache = nullptr,
        .spill_moe = nullptr,
        .model = model,
        .drafter = drafter,
        .kv_generation = &kv_generation,
        .stream = stream,
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = vram_floor_bytes,
        .retry_vram_floor_bytes = retry_vram_floor_bytes,
        .init_mapped_pages = std::max(1, init_mapped_pages),
        .max_pages = max_kv_pages,
        .current_mapped_pages = prev_pages,
        .min_target_pages = min_target_pages > 0 ? std::clamp(min_target_pages, 1, clamped) : 0,
        .is_initial_map = is_initial,
        .is_wddm = is_wddm,
        .release_to_driver = false,
        .invalidate_before_remap = any_fallback,
        .log_prefix = "deepseek",
    };
    const models::ElasticVmmOutcome res = models::elastic_vmm_grow(ctx, clamped);
    if (kv_res && res.mapped_pages > prev_pages) {
        try {
            kv_resident->ensure_pages(res.mapped_pages, stream);
        } catch (const admission::Exhausted&) {
            models::ElasticVmmContext rb = ctx;
            rb.current_mapped_pages = res.mapped_pages;
            rb.init_mapped_pages = std::max(1, prev_pages);
            rb.model = nullptr;
            rb.kv_generation = nullptr;
            rb.invalidate_before_remap = false;
            (void)models::elastic_vmm_shrink(rb, std::max(1, prev_pages));
            mapped_kv_pages = prev_pages;
            return mapped_kv_pages;
        }
    }
    mapped_kv_pages = res.mapped_pages;
    return mapped_kv_pages;
}

int RuntimeState::shrink_kv_pages(int target_pages, bool release_to_driver,
                                  std::size_t vram_floor_bytes,
                                  std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                                  models::Model* model, draft::Drafter* drafter, Stream stream) {
    const int min_pages = std::max(1, init_mapped_pages);
    const int clamped = std::clamp(target_pages, min_pages, max_kv_pages);
    if (kv_sources.empty()) {
        mapped_kv_pages = std::min(mapped_kv_pages, clamped);
        return mapped_kv_pages;
    }
    if (clamped >= mapped_kv_pages && !release_to_driver) return mapped_kv_pages;

    const bool kv_res = kv_resident_active();
    std::vector<models::KvVmmPlane> planes = build_vmm_planes(kv_sources, kv_res);
    const std::array<Stream, 2> aux_streams{
        side_stream ? side_stream.get() : nullptr,
        engram_copy_stream ? engram_copy_stream.get() : nullptr,
    };
    const bool any_fallback = std::ranges::any_of(
        planes, [](const models::KvVmmPlane& p) { return p.heap != nullptr && p.heap->is_fallback(); });
    const models::ElasticVmmContext ctx{
        .kv_planes = planes,
        .reservoir = &kv_reservoir,
        .moe_cache = nullptr,
        .spill_moe = nullptr,
        .model = model,
        .drafter = drafter,
        .kv_generation = &kv_generation,
        .stream = stream,
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = vram_floor_bytes,
        .retry_vram_floor_bytes = retry_vram_floor_bytes,
        .init_mapped_pages = min_pages,
        .max_pages = max_kv_pages,
        .current_mapped_pages = mapped_kv_pages,
        .min_target_pages = 0,
        .is_initial_map = false,
        .is_wddm = is_wddm,
        .release_to_driver = release_to_driver,
        .invalidate_before_remap = any_fallback,
        .log_prefix = "deepseek",
    };
    const models::ElasticVmmOutcome res = models::elastic_vmm_shrink(ctx, clamped);
    mapped_kv_pages = res.mapped_pages;
    return mapped_kv_pages;
}

bool RuntimeState::describe_state_bundle(std::span<const int32_t> page_ids,
                                         std::optional<SlotRef> state_slot,
                                         std::size_t host_mirror_bytes,
                                         StateBundle& out_bundle) const {
    out_bundle = StateBundle{};
    out_bundle.family_magic = k_state_bundle_magic;
    out_bundle.schema_version = k_state_bundle_schema_version;
    out_bundle.host_mirror_bytes = host_mirror_bytes;
    out_bundle.requires_host_visible_sync = (host_mirror_bytes > 0);

    const bool kv_res = kv_resident_active();
    out_bundle.vram_segments.segments.reserve(kv_sources.size() * 4u + window_rings.size() + 16u);
    for (const auto& src : kv_sources) {
        if (!kv_res && src.comp_page_stride_bytes > 0) {
            cuda::append_coalesced_plane_segments(out_bundle.vram_segments,
                                                  src.compressed_kv_data(),
                                                  src.comp_page_stride_bytes, page_ids,
                                                  mapped_kv_pages);
        }
        if (src.idx_page_stride_bytes > 0) {
            cuda::append_coalesced_plane_segments(out_bundle.vram_segments, src.indexer_k_data(),
                                                  src.idx_page_stride_bytes, page_ids,
                                                  mapped_kv_pages);
        }
    }
    if (state_slot.has_value()) {
        const int phys = resolve_phys_slot(*state_slot);
        const auto pu = static_cast<std::size_t>(phys);
        for (std::size_t l = 0; l < window_rings.size(); ++l) {
            out_bundle.vram_segments.push(window_ring_ptr(static_cast<int>(l), phys),
                                          window_slot_stride_bytes);
        }
        const std::size_t dim_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
        for (const auto& src : kv_sources) {
            out_bundle.vram_segments.push(
                static_cast<std::byte*>(src.state_kv.data()) + pu * dim_bytes, dim_bytes);
            out_bundle.vram_segments.push(
                static_cast<std::byte*>(src.state_score.data()) + pu * dim_bytes, dim_bytes);
            out_bundle.vram_segments.push(static_cast<int32_t*>(src.state_valid.data()) + pu,
                                          sizeof(int32_t));
        }
        const auto& recent = slot_recent_tokens[pu];
        out_bundle.slot_metadata.reserve(5u + kv_sources.size() + recent.size());
        out_bundle.slot_metadata.push_back(k_slot_meta_magic);
        out_bundle.slot_metadata.push_back(k_slot_meta_schema_version);
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(slots.host_slot_pos[pu]));
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(kv_sources.size()));
        for (const auto& src : kv_sources) {
            out_bundle.slot_metadata.push_back(static_cast<int32_t>(src.compress_lens[pu]));
        }
        out_bundle.slot_metadata.push_back(static_cast<int32_t>(recent.size()));
        out_bundle.slot_metadata.insert(out_bundle.slot_metadata.end(), recent.begin(),
                                        recent.end());
    }
    return !out_bundle.empty();
}

bool RuntimeState::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata,
                                       Stream stream) {
    constexpr std::size_t k_header_words = 4u;
    if (metadata.size() < k_header_words + 1u) return false;
    if (metadata[0] != k_slot_meta_magic || metadata[1] != k_slot_meta_schema_version) {
        return false;
    }
    const int32_t pos = metadata[2];
    const int32_t raw_n_src = metadata[3];
    if (pos < 0 || raw_n_src < 0) return false;
    const std::size_t n_src = static_cast<std::size_t>(raw_n_src);
    if (n_src != kv_sources.size()) return false;
    if (metadata.size() < k_header_words + n_src + 1u) return false;
    for (std::size_t i = 0; i < n_src; ++i) {
        if (metadata[k_header_words + i] < 0) return false;
    }
    const int32_t raw_recent_n = metadata[k_header_words + n_src];
    if (raw_recent_n < 0) return false;
    const std::size_t recent_n = static_cast<std::size_t>(raw_recent_n);
    const std::size_t expected_size = k_header_words + n_src + 1u + recent_n;
    if (metadata.size() != expected_size) return false;

    const int phys = resolve_phys_slot(state_slot);
    const auto pu = static_cast<std::size_t>(phys);
    const auto recent_begin =
        metadata.begin() + static_cast<std::ptrdiff_t>(k_header_words + n_src + 1u);
    std::vector<int32_t> next_recent(recent_begin,
                                     recent_begin + static_cast<std::ptrdiff_t>(recent_n));

    slots.host_slot_pos[pu] = pos;
    for (std::size_t i = 0; i < n_src; ++i) {
        auto& src = kv_sources[i];
        src.compress_lens[pu] = metadata[k_header_words + i];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(src.compress_len_dev.data()) + pu,
                                   &src.compress_lens[pu], sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(src.post_compress_len_dev.data()) + pu,
                                   &src.compress_lens[pu], sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
    }
    slot_recent_tokens[pu] = std::move(next_recent);
    return true;
}

int32_t* RuntimeState::host_top_idx_buf(std::size_t count) {
    const std::size_t bytes = count * sizeof(int32_t);
    if (host_top_idx_pinned && host_top_idx_pinned.bytes() >= bytes) {
        return reinterpret_cast<int32_t*>(host_top_idx_pinned.data());
    }
    if (host_top_idx_fallback.size() < count) host_top_idx_fallback.resize(count);
    return host_top_idx_fallback.data();
}

int32_t* RuntimeState::host_slot_idx_buf(std::size_t count) {
    const std::size_t bytes = count * sizeof(int32_t);
    if (host_slot_idx_pinned && host_slot_idx_pinned.bytes() >= bytes) {
        return reinterpret_cast<int32_t*>(host_slot_idx_pinned.data());
    }
    if (host_slot_idx_fallback.size() < count) host_slot_idx_fallback.resize(count);
    return host_slot_idx_fallback.data();
}

void RuntimeState::stage_nvme_wave_h2d(void* dev_dst, const void* host_src, std::size_t bytes,
                                       Stream stream) {
    if (bytes == 0) return;
    if (!nvme_wave_stage_tried) {
        nvme_wave_stage_tried = true;
        constexpr std::size_t k_nvme_wave_stage_bytes = std::size_t{256} << 10;
        if (auto p = cuda::try_pin(k_nvme_wave_stage_bytes); p && p->is_pinned()) {
            nvme_wave_stage_pinned = std::move(*p);
            nvme_wave_stage_done = cuda::Event::create(cudaEventDisableTiming);
        }
    }
    if (!nvme_wave_stage_pinned || !nvme_wave_stage_pinned.is_pinned()) {
        perf::state().note("pageable_h2d",
                           "deepseek::run_layer_moe: NVMe wave staging fell back to pageable H2D");
        CUDA_CHECK(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream));
        return;
    }
    const std::size_t cap = nvme_wave_stage_pinned.bytes();
    const auto* src_bytes = static_cast<const std::byte*>(host_src);
    auto* dst_bytes = static_cast<std::byte*>(dev_dst);
    for (std::size_t off = 0; off < bytes; off += cap) {
        const std::size_t chunk = std::min(cap, bytes - off);
        if (nvme_wave_stage_busy) {
            cuda::sync_stage(nvme_wave_stage_done);
            nvme_wave_stage_busy = false;
        }
        std::memcpy(nvme_wave_stage_pinned.data(), src_bytes + off, chunk);
        CUDA_CHECK(cudaMemcpyAsync(dst_bytes + off, nvme_wave_stage_pinned.data(), chunk,
                                   cudaMemcpyHostToDevice, stream));
        nvme_wave_stage_done.record(stream);
        nvme_wave_stage_busy = true;
    }
}

void RuntimeState::reset_slot_family(int32_t slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const auto su = static_cast<std::size_t>(slot_id);
    slot_recent_tokens[su].clear();
    draft_ckpts[su].active = false;
    for (auto& src : kv_sources) {
        src.compress_lens[su] = 0;
        CUDA_CHECK(cudaMemsetAsync(static_cast<int32_t*>(src.state_valid.data()) + su, 0,
                                   sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(static_cast<int32_t*>(src.compress_len_dev.data()) + su, 0,
                                   sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(static_cast<int32_t*>(src.post_compress_len_dev.data()) + su, 0,
                                   sizeof(int32_t), stream));
    }
}

void RuntimeState::reset_slot(int32_t slot_id, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "deepseek::reset_slot: slot_id out of range");
    reset_slot_family(slot_id, stream);
    slots.clear_slot(slot_id);
}

void RuntimeState::reset(Stream stream) {
    engram_consumed_armed.fill(false);
    for (int s = 0; s < max_slots; ++s) {
        reset_slot(s, stream);
    }
    if (kv_resident_active()) {
        kv_resident->reset_maps(stream);
    }
}

}  // namespace seppia::models::deepseek
