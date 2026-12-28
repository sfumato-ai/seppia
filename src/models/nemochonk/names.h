#pragma once

#include "core/math.h"
#include "core/os.h"
#include "lora/lora.h"
#include "mem/layout.h"
#include "models/nemochonk/arch.h"
#include "seppia/vram.h"
#include "seppia/weights.h"
#include "weights/io/checkpoint.h"
#include "weights/layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::models::nemochonk {

struct MappedKey {
    std::string canonical;
    bool is_scale = false;
    bool is_ignored = false;
    bool is_mtp = false;
    bool is_vision = false;
    int block_idx = -1;
    int expert_idx = -1;
};

bool is_ignored_safetensors_key(std::string_view key) noexcept;

bool is_bf16_excluded_from_mxfp8(std::string_view canonical_key, bool is_gdp_block = false,
                                 bool gdp_layer_lacks_gate_scales = true) noexcept;

std::optional<MappedKey> map_safetensors_key(std::string_view key, const Schedule& sched);

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    const std::vector<std::string_view>& keys, const Schedule& sched);

std::string gguf_block_key(int block_idx, std::string_view suffix);

bool is_mtp_key(std::string_view key, int trunk_blocks = -1) noexcept;

bool is_vision_key(std::string_view key) noexcept;



lora::Stack open_adapters(const ArchConfig& arch, std::span<const lora::File> files);

inline constexpr std::array<float, 28> k_moe_miss_weights = {
    1.412f, 1.412f, 1.412f, 1.353f, 1.324f, 1.265f, 1.059f, 1.059f, 1.059f, 1.059f,
    1.059f, 1.059f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f,
    0.824f, 0.824f, 0.824f, 0.824f, 0.735f, 0.735f, 0.735f, 0.735f,
};

inline constexpr float k_mtp_moe_slot_weight = 6.0f;

struct MoeSpillSlotPlan {
    bool is_spilled = false;
    int floor_slots = 0;
    int mtp_vram_slots = -1;
    std::vector<int> layer_vram_slots;
    std::vector<int> layer_fetch_scratch_slots;
};

struct MtpBodyPack {
    weights::QuantFormat format;
    weights::DensePlanes planes;
};

weights::DensePlanes mtp_native_planes(const weights::Dense& src, std::size_t raw_bytes);
std::optional<MtpBodyPack> mtp_body_pack(const weights::Dense& src, const gpu::Facts& facts);

struct MtpMxfp4Layout {
    std::size_t expert_file_bytes = 0;
    std::array<std::size_t, 2> packed_planes{};
};

class MtpSource {
  public:
    MtpSource(const weights::checkpoint::Bundle& target,
              const std::optional<std::filesystem::path>& drafter_path);
    bool embedded() const noexcept { return !sidecar_; }
    const weights::checkpoint::Bundle& bundle() const noexcept { return sidecar_ ? *sidecar_ : target_; }
    MtpMxfp4Layout tierable_mxfp4(int trunk_blocks) const;
    std::size_t tierable_mxfp4_bytes(int trunk_blocks) const {
        return tierable_mxfp4(trunk_blocks).expert_file_bytes;
    }

  private:
    const weights::checkpoint::Bundle& target_;
    std::optional<weights::checkpoint::Bundle> sidecar_;
};

bool same_checkpoint_path(const std::filesystem::path& a,
                          const std::filesystem::path& b) noexcept;

struct alignas(4096) RepackedMxfp4Header {
    char magic[8]{'S', 'P', 'M', 'X', 'F', 'P', '4', '\0'};
    uint32_t version = 2;
    uint32_t num_layers = 0;
    uint32_t experts = 0;
    uint32_t w2_layout = static_cast<uint32_t>(weights::ExpertLayout::mxfp4_col_g32);
    uint64_t fingerprint = 0;
    uint64_t blocks_hash = 0;
    uint64_t w1_stride_bytes = 0;
    uint64_t w2_stride_bytes = 0;
    uint64_t w2_plane_offset_bytes = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t total_file_bytes = 0;
    uint8_t pad[4096 - 80]{};
};
static_assert(sizeof(RepackedMxfp4Header) == 4096);

weights::ExpertLayout resolve_spilled_mxfp4_w2_layout(bool is_gguf, bool is_file_mmap,
                                                      weights::QuantFormat w13_format,
                                                      weights::QuantFormat w2_format, int hidden,
                                                      int inter,
                                                      bool& noted_gguf_mmap_fallback) noexcept;

std::string repacked_mxfp4_cache_filename(uint64_t fingerprint);

bool validate_repacked_mxfp4_header(const os::MappedFile& mf,
                                    const RepackedMxfp4Header& want) noexcept;

std::vector<std::filesystem::path> repacked_mxfp4_cache_dirs(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir);

std::optional<os::MappedFile> find_repacked_mxfp4_cache(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir,
    const RepackedMxfp4Header& want) noexcept;

std::filesystem::path choose_repack_cache_dir(const std::filesystem::path& model_path,
                                              const std::filesystem::path& qcache_dir,
                                              std::size_t total_file_bytes);

MoeSpillSlotPlan resolve_moe_spill_slots(const gpu::MemoryPlan& plan, const Schedule& schedule,
                                         int num_experts, int top_k);

void reorder_updates_bf16(const uint16_t* src, uint16_t* dst, int n_heads, int num_updates,
                          int head_dim, int cols);

void reorder_updates_f32(const float* src, float* dst, int n_heads, int num_updates, int head_dim,
                         int cols);

void concat_gdp_conv1d_f32(const float* q_conv, const float* k_conv, const float* v_conv,
                           float* dst, int n_heads, int qk_dim, int v_dim, int num_updates,
                           int conv_k);

void wide_read_from_logit(const float* logits, float* out, int n);

void wide_write_from_logit(const float* logits, float* out, int n);

void wide_mix_from_retention_logit(const float* logits, float* out, int n, float max_forget);

void wide_mix_from_gguf_matrix(const float* mat3x3, float* out_diag3);

void gdp_neg_exp_a_log(const float* a_log, float* out, int n);

void quantize_bf16_mxfp8(const uint16_t* w_bf16, const float* qscale_f32_or_null, uint8_t* dst_fp8,
                         uint8_t* dst_e8m0, int rows, int cols);

void pack_bf16_to_q8_0_host(const uint16_t* w_bf16, int8_t* dst_qs, uint16_t* dst_ds, int rows,
                            int cols);

void pack_f32_to_q6_k_host(const float* src, void* dst_blocks, int rows, int cols);

void pack_bf16_to_q6_k_host(const uint16_t* w_bf16, void* dst_blocks, int rows, int cols);

void pack_q8_0_to_q6_k_host(const void* src_q8_0, void* dst_blocks, int rows, int cols);

void dequant_f8_e4m3_to_bf16(const uint8_t* w_fp8, const float* qscale_f32, uint16_t* dst_bf16,
                             int rows, int cols);

struct PrefillArenaDemand {
    std::size_t need_scratch_bytes = 0;
    std::size_t cur_scratch_bytes = 0;
    std::size_t need_io_bytes = 0;
    std::size_t cur_io_bytes = 0;
    std::size_t need_taps_bytes = 0;
    std::size_t cur_taps_bytes = 0;
};

constexpr std::size_t prefill_arena_reclaim_bytes(const PrefillArenaDemand& d,
                                                  std::size_t alloc_gran_bytes = std::size_t{2}
                                                                                 << 20) noexcept {
    const auto aligned_delta = [alloc_gran_bytes](std::size_t need, std::size_t cur) noexcept {
        if (need <= cur) return std::size_t{0};
        const std::size_t delta = need - cur;
        return alloc_gran_bytes > 1u ? math::align_up(delta, alloc_gran_bytes) : delta;
    };
    return vram::sat_add(
        vram::sat_add(aligned_delta(d.need_scratch_bytes, d.cur_scratch_bytes),
                      aligned_delta(d.need_io_bytes, d.cur_io_bytes)),
        aligned_delta(d.need_taps_bytes, d.cur_taps_bytes));
}

void swizzle_mxfp8_scales_host(const uint8_t* linear_e8m0, uint8_t* swizzled_e8m0, int rows,
                               int cols);

}  // namespace seppia::models::nemochonk
