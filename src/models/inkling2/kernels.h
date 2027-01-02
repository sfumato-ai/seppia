#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "models/inkling2/arch.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {

void mix(const seppia::kernels::dense::Mix& args, int hidden, Stream stream);

void mix_pair(const seppia::kernels::dense::Mix& primary, const seppia::kernels::dense::Mix& msg, int hidden,
              Stream stream);

void gate_inputs(const seppia::kernels::dense::GateRows& rows, int num_gates, int tokens, int hidden,
                 void* gin_bf16, Stream stream);

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, int hidden, void* out_bf16, Stream stream);

void put_rows(const void* src_bf16, int count, int hidden, float* dst_f32, Stream stream);

void store_tap(const float* src_f32, int tokens, int hidden, void* out_bf16, int64_t out_stride,
               Stream stream);

void static_conv_decode(const uint16_t* x_bf16, int m, int cols, const float* conv_w,
                        float* conv_state, float* out_f32, float* conv_hist_f32,
                        const uint64_t* tree_mask, Stream stream);

struct AttnPrepArgs {
    const void* proj = nullptr;
    bool proj_is_f32 = false;
    int proj_ld = 0;
    int tokens = 0;
    int pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const uint64_t* tree_mask = nullptr;
    const int8_t* pos_delta = nullptr;
    bool full = false;
    bool log_scaling = false;
    bool update_conv_state = true;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state = nullptr;
    float* conv_v_state = nullptr;
    uint16_t* q_out = nullptr;
    uint16_t* rel_out = nullptr;
    uint16_t* k_out = nullptr;
    uint16_t* v_out = nullptr;
    ArchParams arch{};
};

void attn_prep(const AttnPrepArgs& args, Stream stream);

void attn_ring_update(const uint16_t* k_bf16, const uint16_t* v_bf16, int pos0,
                      const int64_t* pos_dev, int tokens, uint16_t* k_ring, uint16_t* v_ring,
                      int64_t* ring_pos, const ArchParams& arch, Stream stream);

struct AttnPackKvArgs {
    kv::Format format = kv::Format::bf16;
    const uint16_t* k_bf16 = nullptr;
    const uint16_t* v_bf16 = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    ArchParams arch{};
};

void attn_pack_kv(const AttnPackKvArgs& args, Stream stream);

struct AttnEvalArgs {
    const uint16_t* q_bf16 = nullptr;
    const uint16_t* rel_bf16 = nullptr;
    const void* proj = nullptr;
    bool proj_is_f32 = false;
    int proj_ld = 0;
    const float* rel_proj = nullptr;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    const int64_t* ring_pos = nullptr;
    const uint16_t* cur_k_bf16 = nullptr;
    const uint16_t* cur_v_bf16 = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    kv::Format format = kv::Format::bf16;
    int tokens = 0;
    int pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const uint64_t* tree_mask = nullptr;
    const int8_t* pos_delta = nullptr;
    bool full = false;
    uint16_t* out_bf16 = nullptr;
    ArchParams arch{};
};

void attn_eval(const AttnEvalArgs& args, Stream stream);

struct AttnPagedStepArgs {
    const float* proj = nullptr;
    const seppia::kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state_base = nullptr;
    float* conv_v_state_base = nullptr;
    int64_t conv_slot_stride_elems = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t ring_slot_stride_elems = 0;
    int64_t ring_pos_slot_stride_elems = 0;
    void* k_sink_base = nullptr;
    void* v_sink_base = nullptr;
    int64_t sink_slot_stride_elems = 0;
    void* k_win_base = nullptr;
    void* v_win_base = nullptr;
    int64_t win_slot_stride_elems = 0;
    void* kv_stash = nullptr;
    float* conv_k_stash = nullptr;
    float* conv_v_stash = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    kv::Format format = kv::Format::bf16;
    int64_t* kpos_base = nullptr;
    bool full = false;
    bool log_scaling = false;
    bool read_only_verify = false;
    uint16_t* tmp_k = nullptr;
    uint16_t* tmp_v = nullptr;
    uint16_t* out_bf16 = nullptr;
    ArchParams arch{};
};

void attn_decode_paged(const AttnPagedStepArgs& args, Stream stream);

void commit_conv_kv_slots(int num_visits, int max_rows, const seppia::kernels::SlotInput* slots_dev,
                          const int32_t* slot_accepted_dev, int bucket_slots,
                          const float* conv_k_stash_base, const float* conv_v_stash_base,
                          float* conv_k_state_base, float* conv_v_state_base,
                          int64_t conv_slot_stride_elems, int kv_dim, Stream stream);

void commit_sliding_slots(int num_rings, int max_rows, const seppia::kernels::SlotInput* slots_dev,
                          const int32_t* slot_accepted_dev, int bucket_slots,
                          const void* kv_stash_base, void* k_ring_base, void* v_ring_base,
                          int64_t* kpos_base, int64_t ring_slot_stride_elems,
                          int64_t ring_pos_slot_stride_elems, const ArchParams& arch,
                          Stream stream);

void commit_full_kv_slots(kv::Format format, int full_visits, int max_rows,
                          const seppia::kernels::SlotInput* slots_dev, const int32_t* slot_accepted_dev,
                          int bucket_slots, const int32_t* block_tables, int max_pages_per_slot,
                          const void* kv_stash_base, void* const* k_cache, void* const* v_cache,
                          int64_t k_page_stride_bytes, int64_t v_page_stride_bytes,
                          void* const* k_sink_base, void* const* v_sink_base,
                          int64_t sink_slot_stride_elems, void* const* k_win_base,
                          void* const* v_win_base, int64_t win_slot_stride_elems,
                          const ArchParams& arch, Stream stream);

void verify_save(const seppia::kernels::control::StatePtrs& state,
                 const seppia::kernels::control::VerifyBackup& backup, const int64_t* pos_dev,
                 int pos_host, int m, const ArchParams& arch, Stream stream);

void verify_rollback(const seppia::kernels::control::StatePtrs& state,
                     const seppia::kernels::control::VerifyBackup& backup, const float* const hist[4],
                     const int64_t* pos_dev, int pos_host, const int32_t* accepted_dev,
                     int commit_host, int m, const ArchParams& arch, Stream stream);

void compact_kv_full(kv::Format format, int64_t pos0, int m, const uint8_t* path, int path_len,
                     void* k_cache, void* v_cache, void* k_sink, void* v_sink, void* k_win,
                     void* v_win, const ArchParams& arch, Stream stream,
                     const int32_t* block_table = nullptr, int max_pages = 0,
                     int64_t k_page_stride_bytes = 0, int64_t v_page_stride_bytes = 0);

void compact_kv_rings(int64_t pos0, int m, const uint8_t* path, int path_len, uint16_t* k_ring,
                      uint16_t* v_ring, int64_t* ring_pos, const uint16_t* backup_k,
                      const uint16_t* backup_v, const int64_t* backup_pos, const ArchParams& arch,
                      Stream stream);

void compact_conv(float* const conv[4], const float* const backup[4], const float* const hist[4],
                  int m, const uint8_t* path, int path_len, const ArchParams& arch, Stream stream);

}  // namespace seppia::models::inkling2::kernels
