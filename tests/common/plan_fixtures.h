#pragma once

#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::test_fixtures {

inline constexpr std::size_t k_kib = std::size_t{1} << 10;
inline constexpr std::size_t k_mib = std::size_t{1} << 20;
inline constexpr std::size_t k_gib = std::size_t{1} << 30;

struct ModelFixture {
    const char* name = "";
    ModelConfig cfg{};
    gpu::ModelFootprint fp{};
    int dflash_block_size = 8;
    int expected_max_mtp_depth = 0;
    bool has_dflash2 = false;
    bool has_mtp = false;
};

inline gpu::DeviceSnapshot make_device(int device_id, std::size_t total_gib,
                                       std::size_t free_mib, int cc_major, int cc_minor, int sms,
                                       int bw_gbps, bool is_wddm = false,
                                       bool is_uma = false, bool has_nvml = false,
                                       std::size_t nvml_free_mib = 0,
                                       bool supports_p2p = false) noexcept {
    gpu::DeviceSnapshot d{};
    d.device_id = device_id;
    d.total_vram_bytes = total_gib * k_gib;
    d.cuda_free_bytes = std::min(free_mib * k_mib, d.total_vram_bytes);
    d.has_nvml_free = has_nvml;
    d.nvml_free_bytes = has_nvml ? (nvml_free_mib * k_mib) : 0;
    d.is_wddm = is_wddm;
    d.is_unified_memory = is_uma;
    d.supports_p2p_to_primary = supports_p2p;
    d.is_blas_prewarmed = true;
    d.facts.cc_major = cc_major;
    d.facts.cc_minor = cc_minor;
    d.facts.sms = sms;
    d.facts.vram_bytes = d.total_vram_bytes;
    d.facts.mem_bw_gbps = bw_gbps;
    d.facts.l2_bytes = (cc_major >= 12) ? (96 * k_mib)
                                        : (cc_major == 8 && cc_minor >= 9 ? 72 * k_mib : 6 * k_mib);
    d.facts.persisting_l2_max_bytes =
        (cc_major >= 12) ? (60 * k_mib)
                         : (cc_major == 8 && cc_minor >= 9 ? 48 * k_mib : 3 * k_mib);
    d.facts.has_fp8 = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);
    d.facts.has_pdl = (cc_major >= 9);
    d.facts.has_clusters = (cc_major == 9) || (cc_major >= 12 && total_gib >= 96);
    d.facts.has_l2_evict_first = !is_uma;
    d.facts.has_coop_launch = true;
    d.facts.has_graph_conditionals = true;
    d.facts.has_block_scaled_mma = (cc_major >= 12);
    return d;
}

inline gpu::DeviceSnapshot make_gpu_by_vram(std::size_t vram_gib, bool is_wddm = false,
                                            bool is_uma = false,
                                            std::size_t overhead_mib = 512) noexcept {
    const std::size_t free_mib =
        vram_gib * 1024u > overhead_mib ? (vram_gib * 1024u - overhead_mib) : 256u;
    if (vram_gib == 24 && !is_uma) {
        return make_device(0, 24, free_mib, 8, 9, 128, 1008, is_wddm, false);
    }
    if (vram_gib == 32 && !is_uma) {
        return make_device(0, 32, free_mib, 12, 0, 170, 1792, is_wddm, false);
    }
    if (vram_gib >= 96 && !is_uma) {
        return make_device(0, vram_gib, free_mib, 12, 0, 188, 1792, is_wddm, false);
    }
    return make_device(0, vram_gib, free_mib, 8, 9, 128, 1008, is_wddm, is_uma);
}

inline gpu::HostSnapshot make_host(std::size_t total_gib = 64, std::size_t avail_gib = 48,
                                   bool is_windows = false, std::size_t commit_avail_gib = 0,
                                   bool avx2 = true, int cores = 16,
                                   std::size_t pinned_bytes = 0) noexcept {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = total_gib * k_gib;
    h.mem.available_bytes = avail_gib * k_gib;
    h.mem.commit_available_bytes = (commit_avail_gib > 0 ? commit_avail_gib : avail_gib) * k_gib;
    h.pinned_bytes = pinned_bytes;
    h.pin_limit_bytes = default_host_pin_limit_bytes(h.mem.total_bytes, is_windows);
    h.pin_headroom_bytes = is_windows ? (2 * k_gib) : k_gib;
    h.page_bytes = 4096;
    h.is_windows = is_windows;
    h.supports_avx2 = avx2;
    h.usable_physical_cores = cores;
    return h;
}

inline gpu::DeviceSnapshot make_dev_gib(int id, std::size_t total_gib, std::size_t free_gib,
                                        bool is_wddm = false, bool is_uma = false,
                                        bool is_blas_prewarmed = true) noexcept {
    gpu::DeviceSnapshot d = make_device(id, total_gib, free_gib * 1024u, 8, 9, 128, 1008, is_wddm,
                                        is_uma, false, 0, id != 0);
    d.is_blas_prewarmed = is_blas_prewarmed;
    d.facts.has_l2_evict_first = true;
    return d;
}

inline ModelFixture make_qwen4_iq4xs() {
    ModelFixture f{};
    f.name = "Qwen4-35B-A3B-IQ4_XS";
    f.cfg = ModelConfig::qwen4_35b_a3b();
    f.cfg.max_position_embeddings = 1048576;
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true, 16);
    f.fp.static_dense_bytes = 2200 * k_mib;
    f.fp.embed_bytes = 560 * k_mib;
    f.fp.lm_head_bytes = 420 * k_mib;
    f.fp.lm_head_q6_bytes = 280 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{520 * k_mib};
    f.fp.vision_bytes = 860 * k_mib;
    f.fp.vision_dynamic_peak_bytes = 1100 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill = gpu::WorkingSet{320 * k_mib};
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 224 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 224 * k_mib;
    f.fp.has_lowbit_gguf_dense = true;
    f.fp.has_gguf_quant_dense = true;
    f.fp.dense_fp8_repack_delta_bytes = 564 * k_mib;
    f.fp.supports_nvme_experts = false;
    f.fp.max_position_embeddings = 1048576;
    for (int l = 0; l < 40; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 1600 * k_kib,
            .size_class_id = 0,
        });
    }
    f.has_dflash2 = true;
    f.has_mtp = true;
    f.dflash_block_size = 8;
    return f;
}

inline ModelFixture make_qwen36_nvfp4() {
    ModelFixture f{};
    f.name = "Qwen3.6-35B-A3B-NVFP4";
    f.cfg = ModelConfig::qwen35_35b_a3b();
    f.cfg.max_position_embeddings = 262144;
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 2100 * k_mib;
    f.fp.embed_bytes = 540 * k_mib;
    f.fp.lm_head_bytes = 420 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{500 * k_mib};
    f.fp.vision_bytes = 720 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill = gpu::WorkingSet{288 * k_mib};
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 192 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 192 * k_mib;
    f.fp.supports_nvme_experts = false;
    f.fp.max_position_embeddings = 262144;
    for (int l = 0; l < 40; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 1650 * k_kib,
            .size_class_id = 0,
        });
    }
    f.has_dflash2 = true;
    f.has_mtp = true;
    f.dflash_block_size = 8;
    return f;
}

inline ModelFixture make_nemochonk_q4kxl() {
    ModelFixture f{};
    f.name = "NemoChonk-Nano-95B-Q4_K_XL";
    f.cfg.hidden = 4096;
    f.cfg.num_layers = 56;
    f.cfg.num_visits = 56;
    f.cfg.full_visits = 8;
    f.cfg.q_heads = 32;
    f.cfg.kv_heads = 4;
    f.cfg.head_dim = 128;
    f.cfg.inter_size = 1536;
    f.cfg.experts = 128;
    f.cfg.top_k = 6;
    f.cfg.vocab_size = 131072;
    f.cfg.has_vision = true;
    f.cfg.has_mtp = true;
    f.cfg.max_position_embeddings = 1048576;
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 3600 * k_mib;
    f.fp.embed_bytes = 700 * k_mib;
    f.fp.lm_head_bytes = 600 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{512 * k_mib};
    f.fp.vision_bytes = 900 * k_mib;
    f.fp.decode_scratch_bytes = 160 * k_mib;
    f.fp.prefill = gpu::WorkingSet{384 * k_mib};
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 256 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 256 * k_mib;
    f.fp.supports_mmap_experts = true;
    f.fp.supports_cpu_miss_compute = true;
    f.fp.supports_nvme_experts = false;
    f.fp.max_position_embeddings = 1048576;
    for (int l = 0; l < 28; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l * 2,
            .experts = 128,
            .top_k = 6,
            .expert_slab_bytes = 11 * k_mib,
            .size_class_id = 0,
        });
    }
    f.has_mtp = true;
    f.expected_max_mtp_depth = 6;
    return f;
}

inline ModelFixture make_muse_glimmer_bf16() {
    ModelFixture f{};
    f.name = "Muse-Glimmer-30B-BF16";
    f.cfg = ModelConfig::qwen35_35b_a3b();
    f.cfg.num_layers = 32;
    f.cfg.num_visits = 32;
    f.cfg.full_visits = 8;
    f.cfg.experts = 128;
    f.cfg.top_k = 8;
    f.cfg.max_position_embeddings = 262144;
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 2800 * k_mib;
    f.fp.embed_bytes = 600 * k_mib;
    f.fp.lm_head_bytes = 600 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{1500 * k_mib};
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill = gpu::WorkingSet{256 * k_mib};
    f.fp.graph_overhead_bytes = 64 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 128 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 128 * k_mib;
    for (int l = 0; l < 32; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 128,
            .top_k = 8,
            .expert_slab_bytes = 4 * k_mib,
            .size_class_id = 0,
        });
    }
    f.has_dflash2 = true;
    return f;
}

inline ModelFixture make_deepseek_v41_flash() {
    ModelFixture f{};
    f.name = "DeepSeek-V4.1-Flash";
    f.cfg.hidden = 4096;
    f.cfg.num_layers = 32;
    f.cfg.num_visits = 32;
    f.cfg.full_visits = 32;
    f.cfg.q_heads = 32;
    f.cfg.kv_heads = 32;
    f.cfg.head_dim = 128;
    f.cfg.kv_lora_rank = 512;
    f.cfg.qk_rope_head_dim = 64;
    f.cfg.mla_page_tokens = 64;
    f.cfg.inter_size = 1536;
    f.cfg.experts = 64;
    f.cfg.top_k = 6;
    f.cfg.vocab_size = 129280;
    f.cfg.has_mtp = true;
    models::fill_mla_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 2600 * k_mib;
    f.fp.embed_bytes = 512 * k_mib;
    f.fp.lm_head_bytes = 512 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{384 * k_mib};
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill = gpu::WorkingSet{320 * k_mib};
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 96 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 96 * k_mib;
    f.fp.supports_nvme_experts = true;
    for (int l = 0; l < 32; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 64,
            .top_k = 6,
            .expert_slab_bytes = 6 * k_mib,
            .size_class_id = 0,
        });
    }
    f.has_mtp = true;
    f.expected_max_mtp_depth = 3;
    return f;
}

inline ModelFixture make_inkling2_mini() {
    ModelFixture f{};
    f.name = "Inkling2-Mini";
    f.cfg = ModelConfig::inkling2_mini();
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::k8v4, true);
    f.fp.static_dense_bytes = 3200 * k_mib;
    f.fp.embed_bytes = 480 * k_mib;
    f.fp.lm_head_bytes = 480 * k_mib;
    f.fp.drafter.storage = gpu::WorkingSet{320 * k_mib};
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill = gpu::WorkingSet{256 * k_mib};
    f.fp.graph_overhead_bytes = 64 * k_mib;
    f.fp.bytes_per_slot_state = 128 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 64 * k_mib;
    return f;
}

inline ModelFixture make_tiny_4b_vision() {
    ModelFixture f{};
    f.name = "Tiny-4B-Vision";
    f.cfg.hidden = 2560;
    f.cfg.num_layers = 32;
    f.cfg.num_visits = 32;
    f.cfg.full_visits = 32;
    f.cfg.q_heads = 20;
    f.cfg.kv_heads = 4;
    f.cfg.head_dim = 128;
    f.cfg.inter_size = 6912;
    f.cfg.vocab_size = 151936;
    f.cfg.has_vision = true;
    f.cfg.max_position_embeddings = 131072;
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 4200 * k_mib;
    f.fp.embed_bytes = 400 * k_mib;
    f.fp.lm_head_bytes = 400 * k_mib;
    f.fp.vision_bytes = 700 * k_mib;
    f.fp.vision_dynamic_peak_bytes = 900 * k_mib;
    f.fp.decode_scratch_bytes = 64 * k_mib;
    f.fp.prefill = gpu::WorkingSet{192 * k_mib};
    f.fp.graph_overhead_bytes = 32 * k_mib;
    f.fp.bytes_per_slot_state = 32 * k_mib;
    f.fp.has_lowbit_gguf_dense = true;
    f.fp.dense_fp8_repack_delta_bytes = 512 * k_mib;
    f.fp.max_position_embeddings = 131072;
    return f;
}

inline ModelFixture make_1layer_outlier() {
    ModelFixture f = make_qwen4_iq4xs();
    f.name = "Outlier-1Layer-MoE";
    f.cfg.num_layers = 1;
    f.cfg.num_visits = 1;
    f.cfg.full_visits = 1;
    f.fp.moe_layers.resize(1);
    f.fp.static_dense_bytes = 256 * k_mib;
    f.fp.embed_bytes = 64 * k_mib;
    f.fp.lm_head_bytes = 64 * k_mib;
    return f;
}

inline ModelFixture make_1024expert_outlier() {
    ModelFixture f = make_qwen4_iq4xs();
    f.name = "Outlier-1024Expert-MoE";
    f.cfg.experts = 1024;
    f.cfg.top_k = 10;
    f.fp.moe_layers.clear();
    for (int l = 0; l < 8; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 1024,
            .top_k = 10,
            .expert_slab_bytes = 1280 * k_kib,
            .size_class_id = 0,
        });
    }
    return f;
}

inline ModelFixture make_2m_ctx_outlier() {
    ModelFixture f = make_qwen4_iq4xs();
    f.name = "Outlier-2M-Ctx";
    f.cfg.max_position_embeddings = 2097152;
    f.fp.max_position_embeddings = 2097152;
    return f;
}

inline dflash2::Config make_dflash2_config(bool with_full_attn = true) {
    dflash2::Config cfg{};
    cfg.hidden_size = 2048;
    cfg.intermediate_size = 6144;
    cfg.num_layers = 5;
    cfg.num_attention_heads = 16;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 248320;
    cfg.valid_vocab_size = 248320;
    cfg.sliding_window = 4096;
    cfg.use_sliding_window = true;
    cfg.block_size = 8;
    cfg.mask_token_id = 1;
    cfg.selector_rank = 512;
    cfg.selector_top_k = 16;
    cfg.target_layer_ids = {3, 11, 19, 27, 35};
    cfg.layer_is_sliding = {1, 1, 1, 1, static_cast<uint8_t>(with_full_attn ? 0 : 1)};
    cfg.layer_uses_rope = {1, 1, 1, 1, 0};
    return cfg;
}

}  // namespace seppia::test_fixtures
