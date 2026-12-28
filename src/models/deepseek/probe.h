#pragma once

#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "vision/layout.h"

#include <filesystem>
#include <stdexcept>
#include <vector>

namespace seppia::models::deepseek {

draft::Kind native_drafter(const weights::checkpoint::Bundle& bundle, const ModelConfig& model);

struct VisionConfig {
    int hidden_size = k_vit_hidden;
    int num_layers = k_vit_layers;
    int num_heads = k_vit_heads;
    int head_dim = k_vit_head_dim;
    int intermediate_size = k_vit_inter;
    int patch_size = k_vit_patch_size;
    int merge_size = k_vit_merge_size;
    float rms_norm_eps = k_rms_norm_eps;
    float rope_theta = k_rope_theta_local;
    vision::GridSpec grid = k_vision_grid;
};

struct Schedule {
    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layer_ids;
    std::vector<int> index_source_layer_ids;
    std::vector<int> engram_layer_ids;
    int mtp_layers = k_mtp_layers;
    int mtp_experts = k_mtp_experts;
    int mtp_top_k = k_mtp_top_k;
    VisionConfig vision{};

    static Schedule default_schedule(int num_layers = k_num_layers);
    static Schedule from_model_path(const std::filesystem::path& model_path,
                                    const ModelConfig& cfg);

    int kv_source_of(int layer) const noexcept;
    int index_source_of(int layer) const noexcept;
    int compress_ratio_of(int layer) const noexcept;
    bool is_kv_source(int layer) const noexcept;
    bool is_index_source(int layer) const noexcept;
    bool is_engram_layer(int layer) const noexcept;
    int kv_source_slot(int layer) const noexcept;
    int num_kv_sources() const noexcept;
    int page_tokens() const noexcept;
    int kv_bytes_per_token(bool fp16) const noexcept;
};

struct RollbackCompressResult {
    int compress_len = 0;
    int state_valid = 0;
};

constexpr RollbackCompressResult compute_rollback_compress_state(int start_pos,
                                                                 int saved_compress_len,
                                                                 int n_accepted,
                                                                 int ratio) noexcept {
    const int r = ratio > 1 ? ratio : 1;
    if (r == 1) {
        return RollbackCompressResult{saved_compress_len + n_accepted, 0};
    }
    const int prev_valid = ((start_pos % r) + r) % r;
    const int total = prev_valid + n_accepted;
    return RollbackCompressResult{saved_compress_len + total / r, total % r};
}

struct DecoderSuffixBounds {
    int full_start = 0;
    int full_rows = 0;
    int warm_start = 0;
    int warm_rows = 0;
};

constexpr DecoderSuffixBounds compute_decoder_suffix_bounds(int total_tokens, int layer,
                                                            int num_layers,
                                                            int last_kv_source_layer,
                                                            int window_size,
                                                            int final_rows = 1) noexcept {
    DecoderSuffixBounds b{};
    if (total_tokens <= 0) return b;
    if (layer <= last_kv_source_layer || layer >= num_layers) {
        b.full_start = 0;
        b.full_rows = total_tokens;
        return b;
    }
    const int step = window_size > 1 ? (window_size - 1) : 0;
    const int layers_after = (num_layers - 1) > layer ? ((num_layers - 1) - layer) : 0;
    const int64_t need = static_cast<int64_t>(final_rows > 1 ? final_rows : 1) +
                         static_cast<int64_t>(layers_after) * static_cast<int64_t>(step);
    b.full_rows = static_cast<int>(need < static_cast<int64_t>(total_tokens)
                                       ? need
                                       : static_cast<int64_t>(total_tokens));
    b.full_start = total_tokens - b.full_rows;
    b.warm_start = (b.full_start > step) ? (b.full_start - step) : 0;
    b.warm_rows = b.full_start - b.warm_start;
    return b;
}

struct WorkingSetEstimate {
    std::size_t scratch_bytes = 0;
    std::size_t mask_bytes = 0;
    std::size_t engram_stage_bytes = 0;
    std::size_t prefill_io_bytes = 0;
    std::size_t q8_workspace_bytes = 0;
    std::size_t state_misc_bytes = 0;
    std::size_t expert_vmm_slack_bytes = 0;
    std::size_t total_vram_bytes = 0;
};

WorkingSetEstimate estimate_working_set_bytes(const ModelConfig& cfg, const Schedule& sched,
                                              int chunk_tokens, int probe_ctx_tokens,
                                              bool has_fp8, std::size_t offloaded_vmm_planes = 0,
                                              std::size_t vmm_granularity_bytes = std::size_t{2}
                                                                                  << 20) noexcept;

kv::Format validate_runtime_contract(kv::Format kv_fmt, const weights::edit::Plan& edit_plan);

struct VisionLayerLayout {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wqkv = 0;
    std::size_t wo = 0;
    std::size_t w_gate_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueLayout {
    std::size_t post_ln_w = 0;
    std::size_t aligner_fc1 = 0;
    std::size_t aligner_fc2 = 0;
    std::size_t img_start = 0;
    std::size_t img_newline = 0;
    std::size_t img_end = 0;
};

struct VisionLayout {
    vision::TowerLayout tower{};
    vision::TowerDims dims{};
    VisionLayerLayout layer_off{};
    VisionEpilogueLayout epi_off{};
};

inline VisionLayout plan_vision_weights(const VisionConfig& cfg, int llm_hidden) {
    if (cfg.num_layers <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
        cfg.num_heads <= 0 || cfg.hidden_size % cfg.num_heads != 0 ||
        cfg.head_dim != cfg.hidden_size / cfg.num_heads || cfg.merge_size != k_vit_merge_size) {
        throw std::invalid_argument("deepseek: unsupported vision geometry");
    }
    VisionLayout out{};
    out.dims = vision::tower_dims(cfg.hidden_size, cfg.intermediate_size, cfg.patch_size,
                                  cfg.merge_size, llm_hidden);
    const auto& [d, inter, patch_in, merge_in, llm_d] = out.dims;
    Bump pro_b;
    (void)vision::alloc_off(pro_b, vision::product(vision::product(d, patch_in), 2));
    out.tower.prologue_bytes = pro_b.used_bytes();

    Bump lay_b;
    out.layer_off.ln1_w = vision::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.ln2_w = vision::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.wqkv = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 6));
    out.layer_off.wo = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 2));
    out.layer_off.w_gate_up =
        vision::alloc_off(lay_b, vision::product(vision::product(inter, d), 4));
    out.layer_off.w_down = vision::alloc_off(lay_b, vision::product(vision::product(d, inter), 2));
    out.tower.layer_stride_bytes = lay_b.used_bytes();

    Bump ep_b;
    out.epi_off.post_ln_w = vision::alloc_off(ep_b, d * sizeof(float));
    out.epi_off.aligner_fc1 =
        vision::alloc_off(ep_b, vision::product(vision::product(llm_d, merge_in), 2));
    out.epi_off.aligner_fc2 =
        vision::alloc_off(ep_b, vision::product(vision::product(llm_d, llm_d), 2));
    out.epi_off.img_start = vision::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_newline = vision::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_end = vision::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.tower.epilogue_bytes = ep_b.used_bytes();
    out.tower.finalize(cfg.num_layers);

    return out;
}

struct VisionImagePlan {
    vision::ImageMemory memory{};
    int grid_h = 0;
    int grid_w = 0;
    int llm_h = 0;
    int llm_w = 0;
    int n_patches = 0;
    int merged_tokens = 0;
    std::size_t rgb = 0;
    std::size_t stage = 0;
    std::size_t blas = 0;
    std::size_t patches = 0;
    std::size_t hpos = 0;
    std::size_t wpos = 0;
    std::size_t x = 0;
    std::size_t xn = 0;
    std::size_t qkv = 0;
    std::size_t attention = 0;
    std::size_t gate_up = 0;
    std::size_t activation = 0;
    std::size_t merged = 0;
    std::size_t fc1 = 0;
    std::size_t fc2 = 0;
};

inline VisionImagePlan plan_vision_image(const VisionConfig& cfg, int llm_hidden,
                                         std::size_t stage_bytes, int height, int width) {
    const auto rgb = vision::area(height, width, 3);
    const int patch = vision::dimension(cfg.patch_size);
    const int merge = vision::dimension(cfg.merge_size);
    const int d = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    VisionImagePlan p{};
    p.grid_h = 1 + (height - 1) / patch;
    p.grid_w = 1 + (width - 1) / patch;
    p.llm_h = 1 + (p.grid_h - 1) / merge;
    p.llm_w = 1 + (p.grid_w - 1) / merge;
    p.n_patches = vision::area(p.grid_h, p.grid_w);
    p.merged_tokens = vision::area(p.llm_h, p.llm_w);
    const auto tokens = vision::dimension(vision::sum(vision::area(p.llm_h, p.llm_w + 1), 2));
    p.memory.output_bytes = vision::embedding_bytes(tokens, llm_hidden);

    Bump work = Bump::measure();
    const auto alloc = [&](std::size_t bytes) { return vision::alloc_off(work, bytes); };
    const auto matrix = [&](int rows, int cols) { return alloc(vision::embedding_bytes(rows, cols)); };
    p.rgb = alloc(rgb);
    if (stage_bytes) p.stage = alloc(stage_bytes);
    p.blas = alloc(vision::k_blas_ws_bytes);
    p.patches = matrix(p.n_patches, vision::area(patch, patch, 3));
    p.hpos = alloc(vision::product(p.n_patches, sizeof(int32_t)));
    p.wpos = alloc(vision::product(p.n_patches, sizeof(int32_t)));
    p.x = matrix(p.n_patches, d);
    p.xn = matrix(p.n_patches, d);
    p.qkv = matrix(p.n_patches, vision::area(3, d));
    p.attention = matrix(p.n_patches, d);
    p.gate_up = matrix(p.n_patches, vision::area(2, inter));
    p.activation = matrix(p.n_patches, inter);
    p.merged = matrix(p.merged_tokens, vision::area(merge, merge, d));
    p.fc1 = matrix(p.merged_tokens, llm_hidden);
    p.fc2 = matrix(p.merged_tokens, llm_hidden);
    p.memory.temporary_bytes = work.used_bytes(vision::k_align_bytes);
    return p;
}

const Family& family() noexcept;

}  // namespace seppia::models::deepseek
