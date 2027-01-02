#include "core/math.h"
#include "weights/io/safetensors.h"
#include "engine/kv_pool.h"
#include "engine/schedule.h"
#include "pool_case.h"
#include "nn/batch.h"
#include "spec/dflash2/config.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "seppia/spec.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "seppia/mem.h"
#include "test_support.h"
#ifdef SEPPIA_HAS_CUDA
#include "spec/dflash2/dflash2.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_kib = std::size_t{1} << 10;
constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

constexpr const char* k_qwen4_dflash2_json = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "rope_theta": 10000000,
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default"
  },
  "attention_sink_bias": false,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16"
})";

#ifdef SEPPIA_HAS_CUDA
constexpr const char* k_inkling_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})";

constexpr const char* k_dense_large_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 6656,
  "intermediate_size": 19968,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-05,
  "rope_parameters": {
    "rope_theta": 500000.0,
    "rope_type": "default"
  },
  "vocab_size": 202048,
  "is_causal": false,
  "num_target_layers": 52,
  "sliding_window": 2048,
  "use_sliding_window": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  }
})";

constexpr const char* k_mixed_ring_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 3072,
  "intermediate_size": 12288,
  "num_hidden_layers": 5,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "vocab_size": 262144,
  "is_causal": false,
  "sliding_window": 4096,
  "use_sliding_window": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention"
  ],
  "no_rope_layers": [4],
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 999,
    "target_layer_ids": [0, 10, 19, 29, 39],
    "conv_kernel_size": 4,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 32,
    "tap_mode": "block_readout"
  }
})";
#endif

struct CheckLog {
    struct Entry {
        std::string section;
        std::string message;
    };
    std::vector<Entry> failures;
    std::size_t total_checks = 0;

    void check(bool cond, std::string_view section, const std::string& msg) {
        ++total_checks;
        if (!cond) {
            failures.push_back(Entry{std::string(section), msg});
        }
    }
};

struct VramTier {
    std::string_view name;
    std::size_t total_gib;
    std::size_t free_gib;
    int cc_major;
    int cc_minor;
    int sms;
    bool has_fp8;
    bool has_block_scaled;
    bool is_wddm;
};

struct HostTier {
    std::string_view name;
    std::size_t total_gib;
    std::size_t avail_gib;
    bool is_windows;
    bool supports_avx2;
    int usable_cores;
};

struct CheckpointSpec {
    std::string_view id;
    models::ArchFamily family;
    int moe_layers;
    int experts;
    int top_k;
    std::size_t static_dense_mib;
    std::size_t embed_mib;
    std::size_t lm_head_mib;
    std::size_t lm_head_q6_mib;
    std::size_t expert_slab_kib;
    bool supports_cpu_miss;
    bool supports_mmap;
    bool supports_nvme;
    std::size_t aux_mmap_mib;
    bool has_lowbit_gguf_dense;
    bool has_gguf_quant_dense;
    std::size_t drafter_mib;
};

struct BuiltFixture {
    CheckpointSpec spec{};
    mem::ModelFootprint footprint{};
};

mem::DeviceSnapshot make_device(const VramTier& tier) {
    mem::DeviceSnapshot dev{};
    dev.device_id = 0;
    dev.total_vram_bytes = tier.total_gib * k_gib;
    dev.cuda_free_bytes = tier.free_gib * k_gib;
    dev.nvml_free_bytes = tier.free_gib * k_gib;
    dev.has_nvml_free = true;
    dev.is_wddm = tier.is_wddm;
    dev.is_unified_memory = false;
    dev.supports_p2p_to_primary = false;
    dev.is_blas_prewarmed = true;
    dev.vmm_granularity_bytes = 2 * k_mib;
    dev.facts.cc_major = tier.cc_major;
    dev.facts.cc_minor = tier.cc_minor;
    dev.facts.sms = tier.sms;
    dev.facts.vram_bytes = tier.total_gib * k_gib;
    dev.facts.has_fp8 = tier.has_fp8;
    dev.facts.has_block_scaled_mma = tier.has_block_scaled;
    dev.facts.has_l2_evict_first = true;
    dev.facts.has_coop_launch = true;
    return dev;
}

mem::HostSnapshot make_host(const HostTier& tier) {
    mem::HostSnapshot host{};
    host.mem.total_bytes = tier.total_gib * k_gib;
    host.mem.available_bytes = tier.avail_gib * k_gib;
    host.mem.commit_available_bytes = tier.avail_gib * k_gib;
    host.pinned_bytes = 0;
    host.pin_limit_bytes = default_host_pin_limit_bytes(host.mem.total_bytes, tier.is_windows);
    host.pin_headroom_bytes = tier.is_windows ? (std::size_t{2} * k_gib) : (std::size_t{1} * k_gib);
    host.page_bytes = 4096;
    host.has_pin_limit_override = false;
    host.is_windows = tier.is_windows;
    host.supports_avx2 = tier.supports_avx2;
    host.usable_physical_cores = tier.usable_cores;
    return host;
}

constexpr std::array<VramTier, 9> k_vram_tiers{{
    {"10g_wddm_3080", 10, 9, 8, 6, 68, false, false, true},
    {"12g_4070", 12, 11, 8, 9, 46, true, false, false},
    {"16g_4080", 16, 15, 8, 9, 76, true, false, false},
    {"20g_linux", 20, 19, 8, 9, 108, true, false, false},
    {"20g_wddm_3080", 20, 19, 8, 6, 68, false, false, true},
    {"24g_3090_sm86", 24, 23, 8, 6, 82, false, false, false},
    {"24g_4090_sm89", 24, 23, 8, 9, 128, true, false, false},
    {"32g_5090_sm120", 32, 31, 12, 0, 170, true, true, false},
    {"96g_pro6000_sm120a", 96, 94, 12, 0, 188, true, true, false},
}};

constexpr std::array<HostTier, 7> k_host_tiers{{
    {"linux_16g", 16, 12, false, true, 8},
    {"linux_32g", 32, 26, false, true, 8},
    {"linux_64g", 64, 48, false, true, 16},
    {"linux_128g", 128, 96, false, true, 16},
    {"win_16g", 16, 11, true, true, 8},
    {"win_32g", 32, 24, true, true, 8},
    {"win_64g", 64, 52, true, true, 16},
}};

constexpr std::array<CheckpointSpec, 20> k_checkpoint_specs{{
    {"q4_iq4xs", models::ArchFamily::qwen4, 40, 256, 8, 1650, 508, 508, 0, 1392, false, false, false, 1600, true, true, 380},
    {"q4_q4km", models::ArchFamily::qwen4, 40, 256, 8, 1850, 508, 508, 0, 1536, false, false, false, 1600, true, true, 380},
    {"q4_q5km", models::ArchFamily::qwen4, 40, 256, 8, 2150, 508, 508, 0, 1824, false, false, false, 1600, true, true, 380},
    {"q4_q6k", models::ArchFamily::qwen4, 40, 256, 8, 2450, 508, 508, 0, 2112, false, false, false, 1600, true, true, 380},
    {"q4_q8_0", models::ArchFamily::qwen4, 40, 256, 8, 3100, 970, 970, 0, 2720, false, false, false, 2048, false, true, 380},
    {"q4_nvfp4_mo", models::ArchFamily::qwen4, 40, 256, 8, 1750, 970, 970, 0, 1440, false, false, false, 1600, false, false, 380},
    {"q4_nvfp4_ct", models::ArchFamily::qwen4, 40, 256, 8, 1780, 970, 970, 0, 1440, false, false, false, 1600, false, false, 380},
    {"q4_fp8", models::ArchFamily::qwen4, 40, 256, 8, 3000, 970, 970, 0, 2624, false, false, false, 2048, false, false, 380},
    {"q4_mxfp8", models::ArchFamily::qwen4, 40, 256, 8, 3050, 970, 970, 0, 2688, false, false, false, 2048, false, false, 380},
    {"q4_bf16", models::ArchFamily::qwen4, 40, 256, 8, 5800, 970, 970, 0, 5120, false, false, false, 3800, false, false, 380},
    {"q4_exl3", models::ArchFamily::qwen4, 40, 256, 8, 1800, 970, 508, 0, 1472, false, false, false, 1600, false, false, 380},
    {"nc_mxfp4", models::ArchFamily::nemochonk, 28, 512, 10, 4500, 1536, 1536, 630, 3264, true, true, false, 0, false, false, 320},
    {"nc_ud_q4kxl", models::ArchFamily::nemochonk, 28, 512, 10, 4200, 1024, 1024, 630, 3584, false, false, false, 0, true, true, 320},
    {"q36_nvfp4", models::ArchFamily::qwen35, 40, 256, 8, 1650, 970, 970, 0, 1440, false, false, false, 0, false, false, 380},
    {"q36_fp8", models::ArchFamily::qwen35, 40, 256, 8, 2850, 970, 970, 0, 2624, false, false, false, 0, false, false, 380},
    {"ds_fp8", models::ArchFamily::deepseek, 60, 384, 8, 4096, 1024, 1024, 0, 8192, false, false, true, 8192, false, false, 300},
    {"ink_q4km", models::ArchFamily::inkling2, 0, 0, 0, 4096, 512, 256, 0, 0, false, false, false, 0, true, true, 300},
    {"mg15_nvfp4", models::ArchFamily::muse_glimmer, 0, 0, 0, 13450, 722, 722, 0, 0, false, false, false, 0, false, false, 1792},
    {"mg15_q4k", models::ArchFamily::muse_glimmer, 0, 0, 0, 13500, 722, 722, 0, 0, false, false, false, 0, true, true, 1792},
    {"mg15_bf16", models::ArchFamily::muse_glimmer, 0, 0, 0, 48000, 2564, 2564, 0, 0, false, false, false, 0, false, false, 1792},
}};

const VramTier& find_vram(std::string_view name) {
    for (const auto& t : k_vram_tiers) {
        if (t.name == name) return t;
    }
    throw test::Failure("unknown vram tier: " + std::string(name));
}

const HostTier& find_host(std::string_view name) {
    for (const auto& t : k_host_tiers) {
        if (t.name == name) return t;
    }
    throw test::Failure("unknown host tier: " + std::string(name));
}

ModelConfig family_model_config(models::ArchFamily fam) {
    switch (fam) {
        case models::ArchFamily::qwen4:
            return ModelConfig::qwen4_35b_a3b();
        case models::ArchFamily::qwen35:
            return ModelConfig::qwen35_35b_a3b();
        case models::ArchFamily::nemochonk:
            return models::find_family(models::ArchFamily::nemochonk)->default_config();
        case models::ArchFamily::deepseek: {
            ModelConfig cfg = models::find_family(models::ArchFamily::deepseek)->default_config();
            cfg.num_layers = 60;
            return cfg;
        }
        case models::ArchFamily::inkling2: {
            ModelConfig cfg = ModelConfig::inkling2_mini();
            cfg.num_layers = 12;
            cfg.num_visits = 12;
            cfg.full_visits = 4;
            cfg.sliding_visits = 8;
            return cfg;
        }
        case models::ArchFamily::muse_glimmer:
            return models::find_family(models::ArchFamily::muse_glimmer)->default_config();
        default:
            break;
    }
    return ModelConfig::qwen4_35b_a3b();
}

BuiltFixture build_fixture_for_device(const CheckpointSpec& spec,
                                      const mem::DeviceSnapshot& dev,
                                      const std::filesystem::path& dummy_dir) {
    const ModelConfig cfg = family_model_config(spec.family);
    models::DetectedModel det{};
    det.family = spec.family;
    det.config = cfg;

    models::FootprintProbeInput in{};
    if (spec.family == models::ArchFamily::deepseek) {
        in.model_path = dummy_dir;
    }
    in.config = cfg;
    in.facts = dev.facts;
    in.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, cfg);
    in.use_pruned_unembed = false;

    mem::ModelFootprint fp = models::probe_footprint(det, in);
    fp.static_dense_bytes = spec.static_dense_mib * k_mib;
    fp.embed_bytes = spec.embed_mib * k_mib;
    fp.lm_head_bytes = spec.lm_head_mib * k_mib;
    fp.lm_head_q6_bytes = spec.lm_head_q6_mib * k_mib;
    fp.pruned_unembed_bytes = 0;
    if (spec.family == models::ArchFamily::muse_glimmer) {
        fp.vision_bytes = 1638 * k_mib;
        fp.vision_dynamic_peak_bytes = 294 * k_mib;
    } else {
        fp.vision_bytes = 900 * k_mib;
        fp.vision_dynamic_peak_bytes = 1200 * k_mib;
    }
    fp.drafter.storage = mem::WorkingSet{spec.drafter_mib * k_mib};
    fp.aux_mmap_bytes = spec.aux_mmap_mib * k_mib;
    fp.has_lowbit_gguf_dense = spec.has_lowbit_gguf_dense;
    fp.has_gguf_quant_dense = spec.has_gguf_quant_dense;
    fp.dense_fp8_repack_delta_bytes = spec.has_lowbit_gguf_dense ? (400 * k_mib) : 0;
    fp.supports_cpu_miss_compute = spec.supports_cpu_miss;
    fp.supports_mmap_experts = spec.supports_mmap;
    fp.supports_nvme_experts = spec.supports_nvme;

    fp.moe_layers.clear();
    fp.moe_layers.reserve(static_cast<std::size_t>(spec.moe_layers));
    for (int l = 0; l < spec.moe_layers; ++l) {
        fp.moe_layers.push_back(mem::LayerExpertFootprint{
            .layer = l,
            .experts = spec.experts,
            .top_k = spec.top_k,
            .expert_slab_bytes = spec.expert_slab_kib * k_kib,
            .size_class_id = 0,
        });
    }
    return BuiltFixture{spec, std::move(fp)};
}

std::vector<BuiltFixture> build_all_fixtures(const std::filesystem::path& dummy_dir) {
    const mem::DeviceSnapshot ref_dev = make_device(find_vram("96g_pro6000_sm120a"));
    std::vector<BuiltFixture> out;
    out.reserve(k_checkpoint_specs.size());

    for (const CheckpointSpec& spec : k_checkpoint_specs) {
        out.push_back(build_fixture_for_device(spec, ref_dev, dummy_dir));
    }
    return out;
}

const BuiltFixture& find_fixture(const std::vector<BuiltFixture>& fixtures, std::string_view id) {
    for (const auto& f : fixtures) {
        if (f.spec.id == id) return f;
    }
    throw test::Failure("unknown fixture id: " + std::string(id));
}

mem::PlanRequest make_plan_req(int ctx, kv::Format fmt, bool drafter = false, int batch = 1,
                               SpillMode spill = SpillMode::auto_pick, int max_decode_m = 8) {
    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx};
    req.kv_format = fmt;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.has_drafter = drafter;
    req.max_batch_slots = batch;
    req.max_decode_m = max_decode_m;
    req.spill_mode = spill;
    return req;
}

engine::KvPoolConfig make_kv_pool_cfg(kv::Format fmt, nn::BranchMode bmode, int max_slots, int pages,
                              int grow_step, int ckpt_slots) noexcept {
    engine::KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = max_slots;
    cfg.reserved_max_pages = pages;
    cfg.mapped_pages = pages;
    cfg.grow_step_pages = grow_step;
    cfg.checkpoint_slots = ckpt_slots;
    cfg.branch_mode = bmode;
    cfg.kv_format = fmt;
    return cfg;
}

double avg_resident_slots(const mem::MemoryPlan& plan) noexcept {
    if (plan.expert_layers.empty()) return 0.0;
    double sum = 0.0;
    for (const auto& lp : plan.expert_layers) {
        sum += static_cast<double>(lp.primary_vram_slots);
    }
    return sum / static_cast<double>(plan.expert_layers.size());
}

void check_memory_conservation(CheckLog& log, std::string_view label, const mem::MemoryPlan& plan,
                               std::span<const mem::DeviceSnapshot> devs,
                               const mem::ModelFootprint& fp, const mem::PlanRequest& req) {
    if (!plan.is_feasible) return;
    log.check(plan.cards.size() == devs.size(), "inv1_conservation",
              std::string(label) + ": cards size mismatch");
    if (plan.cards.size() != devs.size()) return;

    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& card = plan.cards[i];
        log.check(card.estimated_free_vram_bytes >= card.vram_floor_bytes, "inv1_conservation",
                  std::string(label) + ": estimated_free (" +
                      std::to_string(card.estimated_free_vram_bytes / k_mib) +
                      " MiB) < vram_floor (" + std::to_string(card.vram_floor_bytes / k_mib) +
                      " MiB)");
        const std::size_t raw_free =
            devs[i].has_nvml_free
                ? std::min(devs[i].cuda_free_bytes,
                           std::min(devs[i].nvml_free_bytes, devs[i].total_vram_bytes))
                : devs[i].cuda_free_bytes;
        const std::size_t used = mem::sat_add(
            mem::sat_add(card.static_weights_bytes, card.expert_vram_bytes),
            mem::sat_add(card.kv_initial_mapped_bytes, card.scratch_and_graph_bytes));
        const std::size_t total_needed = mem::sat_add(used, card.vram_floor_bytes);
        log.check(total_needed <= raw_free, "inv1_conservation",
                  std::string(label) + ": used+floor (" + std::to_string(total_needed / k_mib) +
                      " MiB) > eff_free (" + std::to_string(raw_free / k_mib) + " MiB)");
    }

    log.check(plan.expert_layers.size() == fp.moe_layers.size(), "inv1_conservation",
              std::string(label) + ": expert_layers size mismatch");
    std::size_t ram_sum = 0;
    for (std::size_t l = 0; l < fp.moe_layers.size(); ++l) {
        const auto& lp = plan.expert_layers[l];
        const auto& lf = fp.moe_layers[l];
        if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 && lp.ram_slots == 0 &&
            lp.nvme_slots == 0) {
            log.check(lp.fetch_scratch_slots == 0, "inv1_conservation",
                      std::string(label) + ": resident layer has non-zero fetch_scratch_slots");
        } else if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 &&
                   lp.ram_slots == lf.experts && lp.nvme_slots == 0) {
            log.check(lp.fetch_scratch_slots == 0, "inv1_conservation",
                      std::string(label) + ": elastic_full layer has non-zero fetch_scratch_slots");
        } else if (lp.peer_vram_slots == lf.experts) {
            log.check(lp.primary_vram_slots == 0 && lp.ram_slots == 0 && lp.nvme_slots == 0,
                      "inv1_conservation",
                      std::string(label) + ": peer-resident layer has conflicting local slots");
        } else {
            log.check(lp.fetch_scratch_slots + lp.primary_vram_slots < lf.experts,
                      "inv1_conservation",
                      std::string(label) + ": spilled layer fetch+primary >= experts");
            log.check(lp.ram_slots + lp.nvme_slots == lf.experts, "inv1_conservation",
                      std::string(label) + ": spilled layer ram+nvme != experts");
            log.check(lp.fetch_scratch_slots == 0, "inv1_conservation",
                      std::string(label) + ": spilled layer has fetch_scratch_slots != 0");
        }
        ram_sum += static_cast<std::size_t>(lp.ram_slots) * lf.expert_slab_bytes;
    }

    if (plan.expert_backing == mem::ExpertBacking::pinned_ram) {
        log.check(plan.expert_ram_bytes == ram_sum, "inv1_conservation",
                  std::string(label) + ": pinned_ram expert_ram_bytes != ram_sum");
    } else if (plan.expert_backing == mem::ExpertBacking::file_mmap) {
        log.check(plan.expert_ram_bytes == 0, "inv1_conservation",
                  std::string(label) + ": file_mmap expert_ram_bytes != 0");
    }

    if (req.is_kv_format_explicit) {
        log.check(plan.resolved_kv_format == req.kv_format, "inv1_conservation",
                  std::string(label) + ": silent KV format downgrade from " +
                      std::string(kv::name_of(req.kv_format)) + " to " +
                      std::string(kv::name_of(plan.resolved_kv_format)));
    }
}

void test_invariant1_combinatorial_conservation(CheckLog& log,
                                              const std::vector<BuiltFixture>& fixtures) {
    for (std::size_t total : {16 * k_gib, 32 * k_gib, 48 * k_gib, 64 * k_gib}) {
        const HostMemInfo wm{total, total - 4 * k_gib, total - 4 * k_gib, 0};
        const std::size_t limit = default_host_pin_limit_bytes(total, true);
        const std::size_t got =
            mem::probe_host_budget(wm, 0, limit, 2 * k_gib, false, true, false);
        log.check(got <= limit, "inv1_host_budget",
                  "Win " + std::to_string(total / k_gib) + "G pin budget exceeded pin limit");
        if (total >= 48 * k_gib) {
            log.check(got > 16 * k_gib, "inv1_host_budget",
                      "Win " + std::to_string(total / k_gib) + "G pin budget stuck <= 16G");
        }
    }
    {
        const HostMemInfo wm{32 * k_gib, 28 * k_gib, 28 * k_gib, 0};
        const std::size_t default_cap =
            mem::probe_host_budget(wm, 0, 16 * k_gib, 2 * k_gib, false, true, false);
        const std::size_t with_ov =
            mem::probe_host_budget(wm, 0, 20 * k_gib, 2 * k_gib, true, true, false);
        log.check(with_ov > default_cap && with_ov == 20 * k_gib, "inv1_host_budget",
                  "Win override did not unlock explicit host pin cap");
    }

    const mem::DeviceSnapshot dev96 = make_device(find_vram("96g_pro6000_sm120a"));
    const mem::HostSnapshot host128 = make_host(find_host("linux_128g"));
    const std::array<mem::DeviceSnapshot, 1> d96{dev96};

    for (const BuiltFixture& fx : fixtures) {
        for (const auto& [kv_name, fmt] : kv::k_format_names) {
            const bool supported =
                fx.footprint.kv_by_format[static_cast<std::size_t>(fmt)].bytes_per_page() > 0;
            mem::PlanRequest req_exp{};
            req_exp.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
            req_exp.kv_format = fmt;
            req_exp.is_kv_format_explicit = true;
            req_exp.kv_grow = true;
            req_exp.max_decode_m = 8;
            req_exp.max_batch_slots = 4;
            const auto plan_exp = mem::plan(d96, host128, fx.footprint, req_exp);
            const std::string tag = std::string(fx.spec.id) + "/kv=" + std::string(kv_name);
            if (supported) {
                log.check(plan_exp.is_feasible, "inv1_kv_contract",
                          tag + " explicit supported KV rejected: " + plan_exp.reject_reason);
                check_memory_conservation(log, tag, plan_exp, d96, fx.footprint, req_exp);
            } else {
                log.check(!plan_exp.is_feasible, "inv1_kv_contract",
                          tag + " explicit unsupported KV silently accepted");
                log.check(plan_exp.reject_reason.find("unsupported") != std::string::npos,
                          "inv1_kv_contract",
                          tag + " reject_reason missing 'unsupported': " + plan_exp.reject_reason);
            }

            mem::PlanRequest req_auto = req_exp;
            req_auto.is_kv_format_explicit = false;
            const auto plan_auto = mem::plan(d96, host128, fx.footprint, req_auto);
            log.check(plan_auto.is_feasible, "inv1_kv_auto",
                      tag + " auto KV rejected: " + plan_auto.reject_reason);
            if (fx.footprint.prefer_default_kv_format) {
                log.check(plan_auto.resolved_kv_format == fx.footprint.default_kv_format,
                          "inv1_kv_auto",
                          tag + " auto KV resolved to " +
                              std::string(kv::name_of(plan_auto.resolved_kv_format)) +
                              " instead of default " +
                              std::string(kv::name_of(fx.footprint.default_kv_format)));
            }
            check_memory_conservation(log, tag + "/auto", plan_auto, d96, fx.footprint, req_auto);
        }
    }

    constexpr std::array<int, 4> k_ctxs{65536, 262144, 524288, 1048576};
    constexpr std::array<int, 4> k_batches{1, 3, 4, 8};
    constexpr std::array<int, 4> k_decode_ms{8, 16, 32, 64};
    constexpr std::array<kv::Format, 7> k_sweep_kvs{
        kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
        kv::Format::seal42, kv::Format::seal3, kv::Format::seal2};

    for (const BuiltFixture& fx : fixtures) {
        for (const VramTier& vt : k_vram_tiers) {
            const std::array<mem::DeviceSnapshot, 1> devs{make_device(vt)};
            for (const HostTier& ht : k_host_tiers) {
                if (vt.is_wddm != ht.is_windows && vt.total_gib == 20) continue;
                const mem::HostSnapshot host = make_host(ht);
                for (kv::Format fmt : k_sweep_kvs) {
                    if (fx.footprint.kv_by_format[static_cast<std::size_t>(fmt)].bytes_per_page() == 0) {
                        continue;
                    }
                    const int ctx = k_ctxs[(static_cast<std::size_t>(vt.total_gib) +
                                            static_cast<std::size_t>(fmt)) %
                                           k_ctxs.size()];
                    const int batch = k_batches[(static_cast<std::size_t>(ht.total_gib) +
                                                 static_cast<std::size_t>(fmt)) %
                                                k_batches.size()];
                    const int decode_m = k_decode_ms[(static_cast<std::size_t>(vt.total_gib) +
                                                      static_cast<std::size_t>(ht.total_gib) +
                                                      static_cast<std::size_t>(fmt)) %
                                                     k_decode_ms.size()];
                    for (bool kv_grow : {true, false}) {
                        mem::PlanRequest req{};
                        req.ctx = mem::CtxLimit{kv_grow ? mem::CtxMode::fixed : mem::CtxMode::auto_fit,
                                                ctx};
                        req.kv_format = fmt;
                        req.is_kv_format_explicit = true;
                        req.kv_grow = kv_grow;
                        req.max_batch_slots = batch;
                        req.max_decode_m = decode_m;
                        req.has_drafter = (vt.total_gib >= 12);
                        req.vision_preference =
                            (batch == 3) ? gpu::VisionPreference::dynamic
                                         : gpu::VisionPreference::off;
                        req.spill_mode = SpillMode::auto_pick;
                        req.ple_io = PleIoPreference::auto_pick;
                        const auto plan = mem::plan(devs, host, fx.footprint, req);
                        const std::string lbl = std::string(fx.spec.id) + "/" +
                                                std::string(vt.name) + "/" + std::string(ht.name) +
                                                "/kv=" + std::string(kv::name_of(fmt)) + "/ctx=" +
                                                std::to_string(ctx) + "/m=" +
                                                std::to_string(decode_m) + "/grow=" +
                                                (kv_grow ? "on" : "off");
                        if (plan.is_feasible) {
                            check_memory_conservation(log, lbl, plan, devs, fx.footprint, req);
                            if (plan.expert_backing == mem::ExpertBacking::pinned_ram) {
                                log.check(plan.expert_ram_bytes <= host.pin_limit_bytes,
                                          "inv1_conservation",
                                          lbl + ": expert_ram_bytes exceeded host pin_limit");
                            }
                        } else {
                            log.check(!plan.reject_reason.empty(), "inv1_fail_closed",
                                      lbl + ": infeasible plan missing reject_reason");
                        }
                    }
                }
            }
        }
    }

    const BuiltFixture& nc = find_fixture(fixtures, "nc_mxfp4");
    const std::array<mem::DeviceSnapshot, 1> d24{make_device(find_vram("24g_4090_sm89"))};
    const mem::HostSnapshot h128 = make_host(find_host("linux_128g"));
    for (bool has_avx2 : {true, false}) {
        for (bool has_lora : {false, true}) {
            mem::HostSnapshot h = h128;
            h.supports_avx2 = has_avx2;
            for (SpillMode sm : {SpillMode::auto_pick, SpillMode::hybrid, SpillMode::gpu}) {
                mem::PlanRequest req{};
                req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
                req.kv_format = kv::Format::fp8;
                req.is_kv_format_explicit = true;
                req.kv_grow = true;
                req.max_decode_m = 8;
                req.spill_mode = sm;
                req.has_dynamic_moe_lora = has_lora;
                const auto p = mem::plan(d24, h, nc.footprint, req);
                const bool hybrid_allowed = has_avx2 && !has_lora;
                if (sm == SpillMode::hybrid && !hybrid_allowed) {
                    log.check(!p.is_feasible, "inv1_spill_gate",
                              "explicit hybrid accepted despite ineligible host/lora");
                } else {
                    log.check(p.is_feasible, "inv1_spill_gate",
                              "nc_mxfp4 spill case unexpectedly failed: " + p.reject_reason);
                    check_memory_conservation(log, "nc_mxfp4/spill_gate", p, d24, nc.footprint, req);
                    if (sm == SpillMode::auto_pick) {
                        log.check(p.resolved_spill_mode ==
                                      (hybrid_allowed ? SpillMode::hybrid : SpillMode::gpu),
                                  "inv1_spill_gate", "auto spill mode mismatch");
                    }
                }
            }
        }
    }
}

void test_ampere_seal3_host_ple(CheckLog& log, const std::vector<BuiltFixture>& fixtures) {
    constexpr std::string_view k_case = "sm86_seal3_host_ple";
    const std::array devs{make_device(find_vram("24g_3090_sm86"))};
    const auto host = make_host(find_host("linux_64g"));
    test::TempDir df("rm_sm86_dflash2");
    test::write_text_file(df.child("config.json"), k_qwen4_dflash2_json);
    models::DetectedModel detected{};
    detected.family = models::ArchFamily::qwen4;
    detected.config = family_model_config(detected.family);
    models::FootprintProbeInput in{};
    in.config = detected.config;
    in.facts = devs[0].facts;
    in.profile = mem::pick(in.facts, mem::Preset::auto_pick, {}, in.config);
    in.profile.drafter = spec::Kind::dflash2;
    in.profile.precision.draft = weights::QuantFormat::int8;
    in.profile.precision.kv = kv::Format::seal3;
    in.has_drafter = true;
    in.drafter_path = df.path();
    in.probe_draft_footprint = &spec::dflash2::probe_draft_footprint;
    auto fp = models::probe_footprint(detected, in);
    const auto cfg = spec::dflash2::parse_config_json(k_qwen4_dflash2_json);
    const auto base = spec::dflash2::estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int8,
                                                           cfg.sliding_window, false);
    log.check(fp.drafter.storage.minimum_bytes > base && fp.default_kv_format == kv::Format::int8,
              k_case, "sm86 probe lost DFlash2 runtime or selected FP8");
    auto req = make_plan_req(512000, kv::Format::seal3, true, 1);
    req.ctx.mode = mem::CtxMode::auto_fit;
    req.is_embed_host = true;
    req.vision_preference = gpu::VisionPreference::dynamic;
    const auto plain = mem::plan(devs, host, fp, req);
    log.check(plain.is_feasible && plain.pool.kv.ctx_tokens == req.ctx.tokens,
              k_case, "unmodified probe failed: " + plain.reject_reason);
    const auto& weights = find_fixture(fixtures, "q4_q4km").footprint;
    fp.static_dense_bytes = weights.static_dense_bytes;
    fp.embed_bytes = weights.embed_bytes;
    fp.lm_head_bytes = weights.lm_head_bytes;
    fp.moe_layers = weights.moe_layers;
    fp.vision_bytes = weights.vision_bytes;
    fp.vision_dynamic_peak_bytes = weights.vision_dynamic_peak_bytes;
    fp.aux_mmap_bytes = 10988u * k_mib;
    for (const auto io : {PleIoPreference::auto_pick, PleIoPreference::ram}) {
        req.ple_io = io;
        const auto plan = mem::plan(devs, host, fp, req);
        log.check(plan.is_feasible && plan.is_embed_host && !plan.dense_fp8_repack &&
                      plan.resolved_kv_format == kv::Format::seal3 &&
                      plan.vision_mode == gpu::VisionMode::dynamic &&
                      plan.resolved_ple_io == PleIoPreference::ram &&
                      plan.ple_host_ram_bytes == fp.aux_mmap_bytes &&
                      plan.pool.kv.ctx_tokens == req.ctx.tokens,
                  k_case, "host PLE / dynamic vision / DFlash2 lost at " +
                              std::to_string(plan.pool.kv.ctx_tokens) + " tokens: " + plan.reject_reason);
        check_memory_conservation(log, k_case, plan, devs, fp, req);
    }
}

void test_invariant2_feasibility_contract(CheckLog& log,
                                          const std::vector<BuiltFixture>& fixtures) {
    auto run_plan = [](const BuiltFixture& fx, std::string_view vram_name,
                       std::string_view host_name, mem::PlanRequest req) {
        const std::array<mem::DeviceSnapshot, 1> devs{make_device(find_vram(vram_name))};
        const mem::HostSnapshot host = make_host(find_host(host_name));
        return mem::plan(devs, host, fx.footprint, req);
    };

    for (std::string_view fid : {"q4_iq4xs", "q4_q4km"}) {
        for (int ctx : {65536, 262144}) {
            const auto p = run_plan(find_fixture(fixtures, fid), "20g_wddm_3080", "win_32g",
                                    make_plan_req(ctx, kv::Format::int8, true));
            log.check(p.is_feasible, "inv2_win20g_32g_ram",
                      std::string(fid) + " + dflash2 ctx=" + std::to_string(ctx) +
                          " on Win 20G+32G RAM infeasible: " + p.reject_reason);
        }
    }

    for (std::string_view gpu_name : {"24g_3090_sm86", "24g_4090_sm89"}) {
        for (kv::Format fmt : {kv::Format::seal2, kv::Format::seal3, kv::Format::seal4,
                                kv::Format::seal42}) {
            const auto p = run_plan(find_fixture(fixtures, "q4_iq4xs"), gpu_name, "linux_64g",
                                    make_plan_req(1048576, fmt, true));
            log.check(p.is_feasible, "inv2_24g_1m_seal",
                      "q4_iq4xs + dflash2 1M kv=" + std::string(kv::name_of(fmt)) + " on " +
                          std::string(gpu_name) + " infeasible: " + p.reject_reason);
        }
    }

    for (bool drafter : {false, true}) {
        for (kv::Format fmt : {kv::Format::int8, kv::Format::seal4}) {
            const auto p = run_plan(find_fixture(fixtures, "q4_iq4xs"), "12g_4070", "linux_32g",
                                    make_plan_req(65536, fmt, drafter));
            log.check(p.is_feasible, "inv2_12g_32g_qwen4",
                      "q4_iq4xs drafter=" + std::string(drafter ? "on" : "off") + " kv=" +
                          std::string(kv::name_of(fmt)) + " on 12G+32G infeasible: " +
                          p.reject_reason);
        }
    }

    for (std::string_view gpu_name : {"24g_3090_sm86", "24g_4090_sm89", "32g_5090_sm120"}) {
        const auto req = make_plan_req(65536, kv::Format::fp8);
        const auto p_mx = run_plan(find_fixture(fixtures, "nc_mxfp4"), gpu_name, "linux_32g", req);
        log.check(p_mx.is_feasible, "inv2_mistral5_mxfp4",
                  "nc_mxfp4 on " + std::string(gpu_name) + " + 32G RAM infeasible: " +
                      p_mx.reject_reason);
        if (p_mx.is_feasible) {
            log.check(p_mx.resolved_spill_mode == SpillMode::hybrid, "inv2_mistral5_mxfp4",
                      "nc_mxfp4 did not resolve SpillMode::hybrid on " + std::string(gpu_name));
            if (gpu_name != "32g_5090_sm120") {
                log.check(p_mx.expert_backing == mem::ExpertBacking::file_mmap,
                          "inv2_mistral5_mxfp4",
                          "nc_mxfp4 on 32G RAM did not resolve file_mmap");
            } else {
                log.check(p_mx.expert_backing == mem::ExpertBacking::pinned_ram ||
                              p_mx.expert_backing == mem::ExpertBacking::file_mmap,
                          "inv2_mistral5_mxfp4",
                          "nc_mxfp4 on 32G 5090 + 32G RAM unexpected backing");
            }
        }

        const auto p_q4 =
            run_plan(find_fixture(fixtures, "nc_ud_q4kxl"), gpu_name, "linux_128g", req);
        log.check(p_q4.is_feasible, "inv2_mistral5_q4kxl",
                  "nc_ud_q4kxl on " + std::string(gpu_name) + " + 128G RAM infeasible: " +
                      p_q4.reject_reason);
    }

    for (kv::Format fmt : {kv::Format::int8, kv::Format::seal4}) {
        const auto p = run_plan(find_fixture(fixtures, "nc_mxfp4"), "12g_4070", "linux_64g",
                                make_plan_req(65536, fmt, false, 1, SpillMode::hybrid));
        log.check(p.is_feasible, "inv2_12g_64g_mistral5",
                  "nc_mxfp4 12G+64G kv=" + std::string(kv::name_of(fmt)) + " infeasible: " +
                      p.reject_reason);
    }

    for (std::string_view fid : {"q4_nvfp4_mo", "q4_nvfp4_ct", "q36_nvfp4"}) {
        const auto p = run_plan(find_fixture(fixtures, fid), "32g_5090_sm120", "linux_64g",
                                make_plan_req(262144, kv::Format::fp8));
        log.check(p.is_feasible, "inv2_32g_blackwell_nvfp4",
                  std::string(fid) + " on 32G sm_120 infeasible: " + p.reject_reason);
        if (p.is_feasible) {
            log.check(!p.has_spilled_experts, "inv2_32g_blackwell_nvfp4",
                      std::string(fid) + " spilled experts on 32G sm_120");
        }
    }

    for (std::string_view fid : {"q4_bf16", "q4_fp8", "q4_mxfp8", "q36_fp8", "nc_mxfp4"}) {
        const auto p = run_plan(find_fixture(fixtures, fid), "96g_pro6000_sm120a", "linux_128g",
                                make_plan_req(262144, kv::Format::fp8, false, 8));
        log.check(p.is_feasible, "inv2_96g_pro6000",
                  std::string(fid) + " on 96G PRO 6000 infeasible: " + p.reject_reason);
        if (p.is_feasible) {
            if (fid != "nc_mxfp4") {
                log.check(!p.has_spilled_experts, "inv2_96g_pro6000",
                          std::string(fid) + " spilled experts on 96G");
            }
            log.check(p.recommended_max_slots >= 8, "inv2_96g_pro6000",
                      std::string(fid) + " recommended_max_slots=" +
                          std::to_string(p.recommended_max_slots) + " < 8 on 96G");
        }
    }

    {
        const BuiltFixture& q4 = find_fixture(fixtures, "q4_iq4xs");
        const std::array<mem::DeviceSnapshot, 1> d24{make_device(find_vram("24g_4090_sm89"))};
        mem::HostSnapshot tight_host{};
        tight_host.mem = HostMemInfo{8 * k_gib, 4 * k_gib, 4 * k_gib, 0};
        tight_host.pin_limit_bytes = default_host_pin_limit_bytes(8 * k_gib, false);
        tight_host.pin_headroom_bytes = 1 * k_gib;
        tight_host.page_bytes = 4096;

        mem::ModelFootprint ple_fp = q4.footprint;
        ple_fp.aux_mmap_bytes = 6 * k_gib;
        ple_fp.moe_layers.clear();
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;

        req.ple_io = PleIoPreference::ram;
        const auto p_ram = mem::plan(d24, tight_host, ple_fp, req);
        log.check(!p_ram.is_feasible && p_ram.reject_reason.find("--ple-io ram") != std::string::npos,
                  "inv2_ple_io", "tight 8G RAM --ple-io ram did not fail closed");

        for (PleIoPreference pref :
             {PleIoPreference::mmap, PleIoPreference::direct, PleIoPreference::auto_pick}) {
            mem::PlanRequest r = req;
            r.ple_io = pref;
            if (pref == PleIoPreference::direct) r.ple_cache_bytes = 256 * k_mib;
            const auto p_ok = mem::plan(d24, tight_host, ple_fp, r);
            log.check(p_ok.is_feasible, "inv2_ple_io",
                      "tight 8G RAM ple_io fallback failed: " + p_ok.reject_reason);
        }
    }

    {
        const BuiltFixture& q4 = find_fixture(fixtures, "q4_iq4xs");
        const std::array<mem::DeviceSnapshot, 1> d12{make_device(find_vram("12g_4070"))};
        const mem::HostSnapshot h64 = make_host(find_host("linux_64g"));
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.max_decode_m = 4;

        req.vision_preference = gpu::VisionPreference::off;
        const auto p_off = mem::plan(d12, h64, q4.footprint, req);
        req.vision_preference = gpu::VisionPreference::dynamic;
        const auto p_dyn = mem::plan(d12, h64, q4.footprint, req);
        req.vision_preference = gpu::VisionPreference::resident;
        const auto p_res = mem::plan(d12, h64, q4.footprint, req);

        log.check(p_off.is_feasible && p_dyn.is_feasible, "inv2_vision_cap",
                  "12G q4_iq4xs vision off/dynamic failed");
        if (p_off.is_feasible && p_dyn.is_feasible && p_res.is_feasible) {
            log.check(avg_resident_slots(p_res) <= avg_resident_slots(p_dyn) &&
                          avg_resident_slots(p_dyn) <= avg_resident_slots(p_off),
                      "inv2_vision_cap", "vision slots not monotonic (resident <= dynamic <= off)");
        }
    }

    for (std::string_view fid : {"mg15_nvfp4", "mg15_q4k"}) {
        const BuiltFixture& fx = find_fixture(fixtures, fid);
        for (std::string_view tight_gpu : {"10g_wddm_3080", "12g_4070", "16g_4080"}) {
            const auto p = run_plan(fx, tight_gpu, "linux_32g", make_plan_req(65536, kv::Format::int8));
            log.check(!p.is_feasible, "inv2_mg15_tight_vram",
                      std::string(fid) + " unexpectedly fit on tight " + std::string(tight_gpu));
        }
        for (std::string_view fit_gpu :
             {"20g_linux", "24g_3090_sm86", "24g_4090_sm89", "32g_5090_sm120",
              "96g_pro6000_sm120a"}) {
            const kv::Format fmt =
                (fit_gpu == "24g_3090_sm86") ? kv::Format::int8 : kv::Format::fp8;
            const auto p = run_plan(fx, fit_gpu, "linux_64g", make_plan_req(65536, fmt));
            log.check(p.is_feasible, "inv2_mg15_fit",
                      std::string(fid) + " on " + std::string(fit_gpu) +
                          " infeasible: " + p.reject_reason);
        }
    }
    {
        const BuiltFixture& bf16 = find_fixture(fixtures, "mg15_bf16");
        const auto p32 =
            run_plan(bf16, "32g_5090_sm120", "linux_128g", make_plan_req(65536, kv::Format::fp8));
        log.check(!p32.is_feasible, "inv2_mg15_bf16_32g", "mg15_bf16 unexpectedly fit on 32G");
        const auto p96 = run_plan(bf16, "96g_pro6000_sm120a", "linux_128g",
                                  make_plan_req(131072, kv::Format::fp8, true, 4,
                                                SpillMode::auto_pick, 64));
        log.check(p96.is_feasible, "inv2_mg15_bf16_96g",
                  "mg15_bf16 on 96G wide M=64 infeasible: " + p96.reject_reason);
    }

    for (std::string_view fid : {"q4_q5km", "nc_mxfp4", "ink_q4km", "ds_fp8"}) {
        const BuiltFixture& fx = find_fixture(fixtures, fid);
        for (std::string_view tight_gpu : {"24g_3090_sm86", "24g_4090_sm89"}) {
            for (std::string_view tight_host : {"linux_16g", "win_16g", "linux_32g"}) {
                for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
                    if (fx.footprint.kv_by_format[static_cast<std::size_t>(fmt)].bytes_per_page() == 0) {
                        continue;
                    }
                    const auto req = make_plan_req(65536, fmt, true, 1, SpillMode::auto_pick, 64);
                    const std::array<mem::DeviceSnapshot, 1> devs{make_device(find_vram(tight_gpu))};
                    const mem::HostSnapshot host = make_host(find_host(tight_host));
                    const auto p = mem::plan(devs, host, fx.footprint, req);
                    const std::string lbl = std::string(fid) + "/" + std::string(tight_gpu) + "/" +
                                            std::string(tight_host) + "/m64";
                    if (p.is_feasible) {
                        check_memory_conservation(log, lbl, p, devs, fx.footprint, req);
                        if (p.expert_backing == mem::ExpertBacking::pinned_ram) {
                            log.check(p.expert_ram_bytes <= host.pin_limit_bytes,
                                      "inv2_tight_wide_ram",
                                      lbl + ": expert_ram_bytes exceeded pin_limit");
                        }
                    } else {
                        log.check(!p.reject_reason.empty(), "inv2_tight_wide_fail_closed",
                                  lbl + ": infeasible wide M=64 missing reject_reason");
                    }
                }
            }
        }
    }

    for (std::string_view fid : {"q4_q5km", "ink_q4km"}) {
        const BuiltFixture& fx = find_fixture(fixtures, fid);
        for (std::string_view hi_gpu : {"32g_5090_sm120", "96g_pro6000_sm120a"}) {
            const auto req = make_plan_req(131072, kv::Format::fp8, true, 4,
                                           SpillMode::auto_pick, 64);
            const auto p = run_plan(fx, hi_gpu, "linux_128g", req);
            log.check(p.is_feasible && !p.has_spilled_experts, "inv2_high_vram_wide_parity",
                      std::string(fid) + " on " + std::string(hi_gpu) +
                          " wide M=64 lost resident parity: " + p.reject_reason);
        }
    }
    log.check(spec::dflash2::effective_draft_row_cap(8, 64) == 32 &&
                  spec::dflash2::effective_draft_row_cap(4, 64) == 64 &&
                  spec::dflash2::effective_draft_row_cap(8, 24) == 24,
              "inv2_dflash2_tight_row_cap", "dflash2 effective_draft_row_cap regression");
}

void test_invariant3_resident_moe_slot_floors(CheckLog& log,
                                              const std::vector<BuiltFixture>& fixtures) {
    const BuiltFixture& q4 = find_fixture(fixtures, "q4_iq4xs");
    const mem::HostSnapshot h64 = make_host(find_host("linux_64g"));

    auto check_floor = [&](std::string_view tag, std::string_view vram_name, kv::Format fmt,
                           int ctx, bool drafter, gpu::VisionMode vision, double min_avg) {
        const std::array<mem::DeviceSnapshot, 1> devs{make_device(find_vram(vram_name))};
        const BuiltFixture tier_q4 = build_fixture_for_device(q4.spec, devs[0], {});
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx};
        req.kv_format = fmt;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = drafter;
        req.vision_preference = gpu::vision_preference_from_mode(vision);
        req.max_decode_m = 8;
        const auto p = mem::plan(devs, h64, tier_q4.footprint, req);
        if (!p.is_feasible) {
            log.check(false, "inv3_slot_floor",
                      std::string(tag) + ": infeasible (" + p.reject_reason + ")");
            return;
        }
        const double avg = avg_resident_slots(p);
        std::ostringstream oss;
        oss << tag << ": avg_resident=" << avg << " / 256 < floor " << min_avg
            << " (static=" << (p.cards[0].static_weights_bytes / k_mib)
            << " MiB, kv_init=" << (p.cards[0].kv_initial_mapped_bytes / k_mib)
            << " MiB, scratch=" << (p.cards[0].scratch_and_graph_bytes / k_mib)
            << " MiB, floor=" << (p.cards[0].vram_floor_bytes / k_mib) << " MiB)";
        log.check(avg >= min_avg, "inv3_slot_floor", oss.str());
    };

    check_floor("20G_dflash2_64k_int8", "20g_linux", kv::Format::int8, 65536, true,
                gpu::VisionMode::off, 200.0);
    check_floor("16G_dflash2_256k_seal2_visdyn", "16g_4080", kv::Format::seal2, 262144, true,
                gpu::VisionMode::dynamic, 140.0);
    check_floor("16G_dflash2_64k_int8", "16g_4080", kv::Format::int8, 65536, true,
                gpu::VisionMode::off, 150.0);
    check_floor("12G_dflash2_512k_seal2_visdyn", "12g_4070", kv::Format::seal2, 524288, true,
                gpu::VisionMode::dynamic, 96.0);
    check_floor("12G_dflash2_1m_seal2_visoff", "12g_4070", kv::Format::seal2, 1048576, true,
                gpu::VisionMode::off, 96.0);
    check_floor("12G_nodraft_64k_int8", "12g_4070", kv::Format::int8, 65536, false,
                gpu::VisionMode::off, 100.0);
    check_floor("24G_dflash2_1m_seal2", "24g_4090_sm89", kv::Format::seal2, 1048576, true,
                gpu::VisionMode::off, 200.0);
    check_floor("24G_dflash2_1m_seal4", "24g_4090_sm89", kv::Format::seal4, 1048576, true,
                gpu::VisionMode::off, 200.0);
    check_floor("24G_dflash2_1m_seal42", "24g_4090_sm89", kv::Format::seal42, 1048576, true,
                gpu::VisionMode::off, 200.0);

    constexpr std::array<std::string_view, 5> k_mono_tiers{
        "10g_wddm_3080", "12g_4070", "16g_4080", "20g_linux", "24g_4090_sm89"};
    const mem::HostSnapshot h128 = make_host(find_host("linux_128g"));
    for (const BuiltFixture& fx : fixtures) {
        if (fx.footprint.moe_layers.empty()) continue;
        double prev_avg = -1.0;
        std::string_view prev_tier;
        bool saw_feasible = false;
        for (std::string_view tn : k_mono_tiers) {
            mem::DeviceSnapshot d = make_device(find_vram(tn));
            d.is_wddm = false;
            const std::array<mem::DeviceSnapshot, 1> devs{d};
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
            req.kv_format = fx.footprint.default_kv_format;
            req.is_kv_format_explicit = false;
            req.kv_grow = true;
            req.max_decode_m = 4;
            const auto p = mem::plan(devs, h128, fx.footprint, req);
            if (!p.is_feasible) {
                log.check(!saw_feasible && !p.reject_reason.empty(), "inv3_monotonicity",
                          std::string(fx.spec.id) + ": infeasible at larger tier " +
                              std::string(tn) + " after " + std::string(prev_tier));
                continue;
            }
            saw_feasible = true;
            const double cur = avg_resident_slots(p);
            if (prev_avg >= 0.0) {
                log.check(cur + 1e-6 >= prev_avg, "inv3_monotonicity",
                          std::string(fx.spec.id) + ": slots(" + std::string(tn) + ")=" +
                              std::to_string(cur) + " < slots(" + std::string(prev_tier) + ")=" +
                              std::to_string(prev_avg));
            }
            prev_avg = cur;
            prev_tier = tn;
        }
    }

    {
        const BuiltFixture& nc = find_fixture(fixtures, "nc_mxfp4");
        const std::array<mem::DeviceSnapshot, 1> d24{make_device(find_vram("24g_4090_sm89"))};
        mem::PlanRequest r_hyb{};
        r_hyb.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        r_hyb.kv_format = kv::Format::fp8;
        r_hyb.is_kv_format_explicit = true;
        r_hyb.kv_grow = true;
        r_hyb.max_decode_m = 8;
        r_hyb.spill_mode = SpillMode::hybrid;
        mem::PlanRequest r_gpu = r_hyb;
        r_gpu.spill_mode = SpillMode::gpu;

        const auto p_hyb = mem::plan(d24, h128, nc.footprint, r_hyb);
        const auto p_gpu = mem::plan(d24, h128, nc.footprint, r_gpu);
        log.check(p_hyb.is_feasible && p_gpu.is_feasible, "inv3_spill_dominance",
                  "nc_mxfp4 hybrid/gpu plan failed");
        if (p_hyb.is_feasible && p_gpu.is_feasible) {
            log.check(p_hyb.cards[0].vram_floor_bytes == 512 * k_mib, "inv3_spill_dominance",
                      "nc_mxfp4 Linux hybrid vram_floor (" +
                          std::to_string(p_hyb.cards[0].vram_floor_bytes / k_mib) +
                          " MiB) != 512 MiB");
            log.check(p_hyb.cards[0].vram_floor_bytes >= p_gpu.cards[0].vram_floor_bytes,
                      "inv3_spill_dominance", "nc_mxfp4 hybrid vram_floor < gpu vram_floor");
            std::array<mem::DeviceSnapshot, 1> d24_wddm = d24;
            d24_wddm[0].is_wddm = true;
            mem::HostSnapshot h128_win = h128;
            h128_win.is_windows = true;
            const auto p_hyb_wddm = mem::plan(d24_wddm, h128_win, nc.footprint, r_hyb);
            const auto p_gpu_wddm = mem::plan(d24_wddm, h128_win, nc.footprint, r_gpu);
            const std::size_t expected_wddm_floor = mem::startup_floor_bytes(
                true, d24_wddm[0].cuda_free_bytes, d24_wddm[0].total_vram_bytes);
            log.check(p_hyb_wddm.is_feasible && p_gpu_wddm.is_feasible &&
                          p_hyb_wddm.cards[0].vram_floor_bytes == expected_wddm_floor &&
                          p_hyb_wddm.cards[0].vram_floor_bytes >=
                              p_gpu_wddm.cards[0].vram_floor_bytes,
                      "inv3_spill_dominance",
                      "nc_mxfp4 WDDM hybrid vram_floor != safety floor");
            log.check(p_hyb.kv_elastic_reclaimable_bytes > p_gpu.kv_elastic_reclaimable_bytes,
                      "inv3_spill_dominance",
                      "nc_mxfp4 hybrid reclaimable (" +
                          std::to_string(p_hyb.kv_elastic_reclaimable_bytes / k_mib) +
                          " MiB) <= gpu reclaimable (" +
                          std::to_string(p_gpu.kv_elastic_reclaimable_bytes / k_mib) + " MiB)");
            const std::size_t hyb_budget =
                p_hyb.cards[0].expert_vram_bytes + p_hyb.cards[0].vram_floor_bytes;
            const std::size_t gpu_budget =
                p_gpu.cards[0].expert_vram_bytes + p_gpu.cards[0].vram_floor_bytes;
            const std::size_t slab_tol =
                nc.footprint.moe_layers.size() * nc.footprint.moe_layers[0].expert_slab_bytes;
            log.check(hyb_budget + slab_tol >= gpu_budget, "inv3_spill_dominance",
                      "nc_mxfp4 hybrid expert_vram+floor (" + std::to_string(hyb_budget / k_mib) +
                          " MiB) fell behind gpu (" + std::to_string(gpu_budget / k_mib) + " MiB)");
        }

        mem::PlanRequest r_q6 = r_hyb;
        r_q6.lm_head_q6 = true;
        const auto p_q6 = mem::plan(d24, h128, nc.footprint, r_q6);
        log.check(p_q6.is_feasible, "inv3_lm_head_q6", "nc_mxfp4 lm_head_q6 plan failed");
        if (p_hyb.is_feasible && p_q6.is_feasible) {
            log.check(p_q6.cards[0].expert_slots_total >= p_hyb.cards[0].expert_slots_total + 200,
                      "inv3_lm_head_q6",
                      "nc_mxfp4 lm_head_q6 gain=" +
                          std::to_string(p_q6.cards[0].expert_slots_total -
                                         p_hyb.cards[0].expert_slots_total) +
                          " < 200");
        }

        test::TempDir df_tmp("rm_nc_dflash2");
        test::write_text_file(df_tmp.child("config.json"), R"({
          "architectures": ["DFlash2DraftModel"],
          "hidden_size": 3072, "intermediate_size": 12288, "num_hidden_layers": 5,
          "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
          "vocab_size": 262144, "sliding_window": 4096, "use_sliding_window": true,
          "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
          "no_rope_layers": [4],
          "dflash_config": {"block_size": 16, "mask_token_id": 999, "conv_kernel_size": 4,
                            "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 32,
                            "tap_mode": "block_readout", "target_layer_ids": [0,10,19,29,39]}
        })");
        const spec::dflash2::Config cfg = spec::dflash2::load_config(df_tmp.path());
        const std::size_t df_i4_uva =
            spec::dflash2::estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int4, 0, true);
        log.check(df_i4_uva >= 400 * k_mib && df_i4_uva <= 440 * k_mib, "inv3_nc_dflash2_probe",
                  "estimate_dflash2_vram_bytes int4+UVA=" + std::to_string(df_i4_uva / k_mib) +
                      " MiB out of [400, 440] MiB");
        mem::ModelFootprint nc_df_fp = nc.footprint;
        nc_df_fp.drafter.storage = mem::WorkingSet{df_i4_uva};
        for (std::string_view tier_name : {"24g_4090_sm89", "32g_5090_sm120"}) {
            const std::array<mem::DeviceSnapshot, 1> d{make_device(find_vram(tier_name))};
            mem::PlanRequest r_df = r_hyb;
            r_df.has_drafter = true;
            const auto p_df = mem::plan(d, h128, nc_df_fp, r_df);
            log.check(p_df.is_feasible, "inv3_nc_dflash2_floor",
                      "nc_mxfp4 + DFlash2 int4+UVA infeasible on " + std::string(tier_name));
            if (p_df.is_feasible) {
                const double floor_slots = (tier_name == "32g_5090_sm120") ? 180.0 : 100.0;
                log.check(avg_resident_slots(p_df) >= floor_slots, "inv3_nc_dflash2_floor",
                          "nc_mxfp4 + DFlash2 int4+UVA on " + std::string(tier_name) +
                              " avg_resident=" + std::to_string(avg_resident_slots(p_df)) +
                              " < " + std::to_string(floor_slots));
            }
        }
    }
}

void test_invariant4_dflash2_workspace_cap(CheckLog& log) {
    using namespace seppia::spec::dflash2;

    const CodebookLayout i4 = plan_codebook_layout(248320, 256, weights::QuantFormat::int4);
    const CodebookLayout i8 = plan_codebook_layout(248320, 256, weights::QuantFormat::int8);
    log.check(i4.total_bytes <= 64 * k_mib, "inv4_dflash2_host",
              "int4 codebook_bytes=" + std::to_string(i4.total_bytes) + " > 64 MiB");
    log.check(i8.total_bytes <= 128 * k_mib, "inv4_dflash2_host",
              "int8 codebook_bytes=" + std::to_string(i8.total_bytes) + " > 128 MiB");

#ifdef SEPPIA_HAS_CUDA
    const auto* aligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1000});

    const std::array<std::pair<std::string_view, Config>, 4> cfgs{{
        {"qwen4_dflash2", parse_config_json(k_qwen4_dflash2_json)},
        {"inkling_dflash2", parse_config_json(k_inkling_dflash2_json)},
        {"dense_large_dflash2", parse_config_json(k_dense_large_dflash2_json)},
        {"mixed_ring_dflash2", parse_config_json(k_mixed_ring_dflash2_json)},
    }};
    const std::array<weights::QuantFormat, 5> draft_fmts{
        weights::QuantFormat::bf16,
        weights::QuantFormat::int8,
        weights::QuantFormat::int4,
        weights::QuantFormat::nvfp4,
        weights::QuantFormat::q4_k,
    };
    const std::array<std::pair<std::string_view, weights::QuantFormat>, 11> unembed_fmts{{
        {"bf16", weights::QuantFormat::bf16},
        {"fp8", weights::QuantFormat::fp8},
        {"int8", weights::QuantFormat::int8},
        {"mxfp8", weights::QuantFormat::mxfp8},
        {"q8_0", weights::QuantFormat::q8_0},
        {"q4_k", weights::QuantFormat::q4_k},
        {"q6_k", weights::QuantFormat::q6_k},
        {"iq1_s", weights::QuantFormat::iq1_s},
        {"iq2_s", weights::QuantFormat::iq2_s},
        {"nvfp4", weights::QuantFormat::nvfp4},
        {"exl3", weights::QuantFormat::exl3},
    }};

    constexpr std::size_t k_draft_cap_bytes = 64 * k_mib;
    constexpr std::size_t k_commit_cap_bytes = 128 * k_mib;

    auto make_ws = [](const Config& cfg, weights::QuantFormat dfmt,
                      const WeightFormatSpec* fmt_spec) {
        const int hidden = cfg.hidden_size;
        const int q_dim = cfg.q_dim();
        const int kv_dim = cfg.kv_dim();
        const int conv_proj = cfg.conv_proj_out();
        const bool use_int4_g32 =
            dfmt != weights::QuantFormat::bf16 &&
            seppia::kernels::dense::is_native_format(dfmt) && (hidden % 128) == 0 &&
            (q_dim % 128) == 0 && (cfg.intermediate_size % 128) == 0;
        const weights::QuantFormat fc_fmt = fmt_spec ? fmt_spec->fc : dfmt;
        const weights::QuantFormat qkv_fmt = fmt_spec ? fmt_spec->qkv : dfmt;
        const weights::QuantFormat heavy_fmt =
            fmt_spec ? fmt_spec->heavy : (use_int4_g32 ? weights::QuantFormat::int4 : dfmt);
        const int heavy_grp = fmt_spec ? fmt_spec->heavy_group_elems : (use_int4_g32 ? 32 : 128);
        const weights::QuantFormat conv_fmt = fmt_spec ? fmt_spec->conv_proj : dfmt;
        const weights::QuantFormat sel_fmt = fmt_spec ? fmt_spec->selector_proj : dfmt;
        auto mk = [](int r, int k, weights::QuantFormat f, int g = 128) {
            nn::Linear lin{};
            lin.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, r, k,
                                   f == weights::QuantFormat::int4 ? g : 0, f};
            lin.chunk_rows = k_ctx_chunk_rows;
            lin.blas_workspace_bytes = std::size_t{4} << 20;
            return lin;
        };
        WeightSet ws{};
        ws.fc = mk(hidden, cfg.num_taps() * hidden, fc_fmt);
        ws.hidden_norm = {nullptr, cfg.rms_norm_eps};
        ws.final_norm = {nullptr, cfg.rms_norm_eps};
        ws.selector_proj = mk(cfg.selector_rank, hidden, sel_fmt);
        ws.layers.resize(static_cast<std::size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            LayerWeights& ly = ws.layers[static_cast<std::size_t>(l)];
            ly.input_norm = {nullptr, cfg.rms_norm_eps};
            ly.post_attn_norm = {nullptr, cfg.rms_norm_eps};
            ly.q_norm = {nullptr, cfg.rms_norm_eps};
            ly.k_norm = {nullptr, cfg.rms_norm_eps};
            ly.qkv_proj = mk(q_dim + 2 * kv_dim, hidden, qkv_fmt);
            ly.kv_proj = mk(2 * kv_dim, hidden, qkv_fmt);
            ly.o_proj = mk(hidden, q_dim, heavy_fmt, heavy_grp);
            ly.mlp.fc1 = mk(2 * cfg.intermediate_size, hidden, heavy_fmt, heavy_grp);
            ly.mlp.fc2 = mk(hidden, cfg.intermediate_size, heavy_fmt, heavy_grp);
            ly.mlp.act = Activation::swiglu;
            ly.mlp.chunk_rows = k_ctx_chunk_rows;
            if (cfg.conv_kernel_size > 0) {
                ly.attn_conv_proj = mk(conv_proj, hidden, conv_fmt);
                ly.mlp_conv_proj = mk(conv_proj, hidden, conv_fmt);
            }
        }
        return ws;
    };

    for (const auto& [cfg_name, cfg] : cfgs) {
        for (weights::QuantFormat dfmt : draft_fmts) {
            WeightFormatSpec fmt_spec{};
            const bool is_prequant = (dfmt == weights::QuantFormat::nvfp4 ||
                                      dfmt == weights::QuantFormat::q4_k);
            if (is_prequant) {
                fmt_spec.fc = dfmt;
                fmt_spec.qkv = dfmt;
                fmt_spec.heavy = dfmt;
                fmt_spec.heavy_group_elems = 0;
                fmt_spec.conv_proj = weights::QuantFormat::bf16;
                fmt_spec.selector_proj = weights::QuantFormat::bf16;
            }
            const WeightFormatSpec* spec_ptr = is_prequant ? &fmt_spec : nullptr;
            const weights::QuantFormat fallback_fmt =
                is_prequant ? weights::QuantFormat::bf16 : dfmt;
            const WeightSet ws = make_ws(cfg, fallback_fmt, spec_ptr);

            for (const auto& [ufmt_name, ufmt] : unembed_fmts) {
                if ((ufmt == weights::QuantFormat::iq1_s || ufmt == weights::QuantFormat::iq2_s ||
                     ufmt == weights::QuantFormat::q4_k || ufmt == weights::QuantFormat::q6_k) &&
                    (cfg.hidden_size % 256) != 0) {
                    continue;
                }
                weights::Dense unembed{};
                unembed.data = aligned_ptr;
                unembed.rows = cfg.vocab_size;
                unembed.cols = cfg.hidden_size;
                unembed.format = ufmt;
                if (ufmt == weights::QuantFormat::exl3) {
                    unembed.exl3_bits = 4;
                    unembed.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
                    unembed.scales = aligned_ptr;
                    unembed.zeros = aligned_ptr;
                } else if (ufmt == weights::QuantFormat::fp8 || ufmt == weights::QuantFormat::int8 ||
                           ufmt == weights::QuantFormat::mxfp8 ||
                           ufmt == weights::QuantFormat::nvfp4) {
                    unembed.scales = aligned_ptr;
                }

                PlacementInput pin{};
                pin.unembed = unembed;
                pin.format = fallback_fmt;
                pin.target_vocab = cfg.vocab_size;
                ShortlistTierPlan tiers = plan_shortlist_tiers(
                    cfg.vocab_size, cfg.selector_top_k, cfg.hidden_size, 0,
                    ufmt == weights::QuantFormat::exl3 ? ShortlistMode::strips
                                                       : ShortlistMode::compact_q4);
                CompactQ4 cq{};
                if (spec::dflash2::kernels::supports_compact_q4_head(unembed)) {
                    cq.tier = tiers.count - 1;
                }
                const Scratch sc = measure_scratch(cfg, ws, pin, tiers, cq);
                log.check(sc.commit <= k_commit_cap_bytes, "inv4_dflash2_commit_ws",
                          std::string(cfg_name) + " commit_ws=" +
                              std::to_string(sc.commit / k_mib) + " MiB > 128 MiB");
                log.check(sc.draft <= k_draft_cap_bytes, "inv4_dflash2_draft_ws",
                          std::string(cfg_name) + " unembed=" + std::string(ufmt_name) +
                              " draft_ws=" + std::to_string(sc.draft / k_mib) + " MiB > 64 MiB");
            }
        }
    }
#endif
}

nn::BatchSpec make_qwen4_batch_spec() noexcept {
    nn::BatchSpec sp{};
    sp.branch_mode = nn::BranchMode::checkpointed;
    sp.page_tokens = 16;
    sp.min_prefix_align_tokens = 16;
    sp.max_slots = 64;
    sp.recommended_max_slots = 32;
    sp.max_kv_pages = 0;
    sp.mapped_kv_pages = 0;
    sp.checkpoint_slots = 32;
    sp.kv_page_bytes = 165 * k_kib;
    sp.slot_state_bytes = 64 * k_mib;
    sp.checkpoint_bytes = 63 * k_mib;
    sp.max_neural_spec_slots = 32;
    sp.max_suffix_spec_slots = 64;
    sp.max_spec_verify_rows = 128;
    sp.spec_verify_row_bytes = 2200 * k_kib;
    return sp;
}

nn::BatchSpec make_muse_glimmer_batch_spec() noexcept {
    nn::BatchSpec sp{};
    sp.branch_mode = nn::BranchMode::checkpointed;
    sp.page_tokens = 16;
    sp.min_prefix_align_tokens = 16;
    sp.max_slots = 32;
    sp.recommended_max_slots = 32;
    sp.max_kv_pages = 0;
    sp.mapped_kv_pages = 0;
    sp.checkpoint_slots = 16;
    sp.kv_page_bytes = 107 * k_kib;
    sp.slot_state_bytes = 80 * k_mib;
    sp.checkpoint_bytes = 78 * k_mib;
    sp.max_neural_spec_slots = 8;
    sp.max_suffix_spec_slots = 32;
    sp.max_spec_verify_rows = 16;
    sp.spec_verify_row_bytes = 1800 * k_kib;
    return sp;
}

void test_invariant5_plan_pool_slots_and_checkpoints(CheckLog& log) {
    const nn::BatchSpec q4_spec = make_qwen4_batch_spec();
    const nn::BatchSpec mg_spec = make_muse_glimmer_batch_spec();
    const spec::SlotCaps dflash2_caps{8, 0, 10 * k_mib};
    constexpr std::size_t k_vram_reserve = (550 + 384) * k_mib;

    {
        testing::PoolCase in{};
        in.spec = mg_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 4;
        in.target_ctx_tokens = 131072;
        in.free_vram_bytes = 4096 * k_mib;
        in.vram_reserve_bytes = k_vram_reserve;
        in.host_ram_available_bytes = 64 * k_gib;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;
        const auto res = testing::resolve(in);
        log.check(res.max_slots == 4, "inv5_mg15_batch4",
                  "mg15 batch=4 collapsed max_slots=" + std::to_string(res.max_slots));
        log.check(res.checkpoint_slots >= 1, "inv5_mg15_batch4",
                  "mg15 batch=4 allocated 0 checkpoint slots");
    }

    {
        const std::size_t target_kv_1966k =
            static_cast<std::size_t>((1966080 + q4_spec.page_tokens - 1) / q4_spec.page_tokens) *
            q4_spec.kv_page_bytes;
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 3;
        in.target_ctx_tokens = 1966080;
        in.free_vram_bytes = 3584 * k_mib;
        in.vram_reserve_bytes = k_vram_reserve;
        in.returned_at_growth = target_kv_1966k;
        in.host_ram_available_bytes = 32 * k_gib;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;
        const auto res = testing::resolve(in);
        log.check(res.max_slots == 3, "inv5_batch3_kvgrow_1966k",
                  "--max-batch 3 --kv-grow on ctx=1966080 collapsed fitted_slots to " +
                      std::to_string(res.max_slots) + " (expected 3)");

        in.returned_at_growth = 0;
        const auto res_unbacked = testing::resolve(in);
        log.check(res_unbacked.max_slots == 0, "inv5_batch3_kvgrow_1966k_unbacked",
                  "--max-batch 3 --kv-grow without elastic reclaim overcommitted max_slots=" +
                      std::to_string(res_unbacked.max_slots));
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 1;
        in.target_ctx_tokens = 65536;
        in.free_vram_bytes = 3584 * k_mib;
        in.vram_reserve_bytes = k_vram_reserve;
        in.host_ram_available_bytes = 32 * k_gib;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;
        const auto res = testing::resolve(in);
        log.check(res.max_slots == 1, "inv5_solo_checkpoint",
                  "requested_max_batch_slots=1 produced max_slots=" +
                      std::to_string(res.max_slots));
        log.check(res.checkpoint_slots >= 1, "inv5_solo_checkpoint",
                  "fitted_slots==1 with spare VRAM allocated checkpoint_slots=" +
                      std::to_string(res.checkpoint_slots) + " (expected >= 1)");
    }

    constexpr std::size_t k_floor_kv_pages = 128;
    const std::size_t floor_kv_bytes = k_floor_kv_pages * q4_spec.kv_page_bytes;

    for (int ctx : {65536, 262144, 524288, 1048576}) {
        const std::size_t target_kv =
            static_cast<std::size_t>((ctx + q4_spec.page_tokens - 1) / q4_spec.page_tokens) *
            q4_spec.kv_page_bytes;
        const std::size_t full_growth = target_kv;
        for (bool kv_grow : {true, false}) {
            for (bool elastic_backed : {false, true}) {
                if (!kv_grow && elastic_backed) continue;
                for (int req_slots : {1, 3, 4, 8}) {
                    for (std::size_t free_mib : {std::size_t{1536}, std::size_t{2560},
                                                 std::size_t{3584}, std::size_t{10240}}) {
                        testing::PoolCase in{};
                        in.spec = q4_spec;
                        in.draft_caps = dflash2_caps;
                        in.requested_max_batch_slots = req_slots;
                        in.target_ctx_tokens = ctx;
                        in.free_vram_bytes = free_mib * k_mib;
                        in.vram_reserve_bytes = k_vram_reserve;
                        in.kv_initial_mapped_pages = k_floor_kv_pages;
                        in.returned_at_growth = elastic_backed ? full_growth : 0;
                        in.host_ram_available_bytes = 32 * k_gib;
                        in.kv_grow = kv_grow;
                        in.use_multi_slot_spec = true;

                        const auto res = testing::resolve(in);
                        const std::size_t avail = in.free_vram_bytes > in.vram_reserve_bytes
                                                      ? (in.free_vram_bytes - in.vram_reserve_bytes)
                                                      : 0;
                        const std::size_t init_kv =
                            static_cast<std::size_t>(res.kv.initial_mapped_pages) *
                            q4_spec.kv_page_bytes;
                        const std::size_t growth_need =
                            kv_grow && target_kv > init_kv
                                ? (target_kv - init_kv)
                                : 0;
                        const std::size_t unbacked =
                            growth_need > in.returned_at_growth
                                ? (growth_need - in.returned_at_growth)
                                : 0;
                        const std::size_t pool_avail =
                            avail > unbacked ? (avail - unbacked) : 0;
                        const std::string tag =
                            "ctx=" + std::to_string(ctx) + " grow=" + (kv_grow ? "on" : "off") +
                            " elastic=" + (elastic_backed ? "on" : "off") +
                            " req=" + std::to_string(req_slots) +
                            " free=" + std::to_string(free_mib) + "MiB";

                        const std::size_t need_for_req =
                            floor_kv_bytes +
                            static_cast<std::size_t>(req_slots - 1) * q4_spec.slot_state_bytes +
                            q4_spec.checkpoint_bytes;
                        if (kv_grow && req_slots > 1 && pool_avail >= need_for_req) {
                            log.check(res.max_slots == req_slots, "inv5_kvgrow_slot_reserve",
                                      tag + ": collapsed max_slots=" +
                                          std::to_string(res.max_slots) + " < req=" +
                                          std::to_string(req_slots));
                        }

                        const std::size_t slot_b =
                            static_cast<std::size_t>(std::max(0, res.max_slots - 1)) *
                            q4_spec.slot_state_bytes;
                        const std::size_t ckpt_b =
                            static_cast<std::size_t>(res.checkpoint_slots) *
                            q4_spec.checkpoint_bytes;
                        const std::size_t ver_b =
                            static_cast<std::size_t>(res.max_spec_verify_rows) *
                            q4_spec.spec_verify_row_bytes;
                        const std::size_t neu_b =
                            res.neural_slots > 1
                                ? static_cast<std::size_t>(res.neural_slots - 1) *
                                      dflash2_caps.neural_slot_bytes
                                : 0;
                        const std::size_t total_used = init_kv + slot_b + ckpt_b + ver_b + neu_b;
                        if (avail >= q4_spec.kv_page_bytes) {
                            log.check(total_used <= avail, "inv5_vram_soundness",
                                      tag + ": used=" + std::to_string(total_used / k_mib) +
                                          " MiB > avail=" + std::to_string(avail / k_mib) + " MiB");
                        }
                        if (kv_grow && avail >= init_kv + unbacked) {
                            log.check(total_used + unbacked <= avail,
                                      "inv5_vram_growth_conservation",
                                      tag + ": used+unbacked=" +
                                          std::to_string((total_used + unbacked) / k_mib) +
                                          " MiB > avail=" + std::to_string(avail / k_mib) + " MiB");
                        }

                        if (res.max_slots == 1 &&
                            pool_avail >= init_kv + q4_spec.checkpoint_bytes) {
                            log.check(res.checkpoint_slots >= 1, "inv5_solo_checkpoint_sweep",
                                      tag + ": max_slots==1 with spare VRAM has checkpoint_slots=0");
                        }
                    }
                }
            }
        }
    }
}

std::vector<int32_t> make_seq(int count, int32_t seed) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = seed + i;
    }
    return out;
}

void test_invariant6_kvpool_all12_lifecycle(CheckLog& log) {
    constexpr int k_page_tokens = 16;
    constexpr int k_turn1_tokens = 4096;
    constexpr int k_turn1_pages = k_turn1_tokens / k_page_tokens;
    constexpr int k_seal_tail_pages = kv::k_seal_eff_tail_tokens / k_page_tokens;

    for (const auto& [fmt_name, fmt] : kv::k_format_names) {
        const bool sealed = kv::is_sealed(fmt);
        for (nn::BranchMode bmode :
             {nn::BranchMode::any_page, nn::BranchMode::checkpointed}) {
            for (int max_slots : {1, 4}) {
                const std::string tag =
                    "kv=" + std::string(fmt_name) + "/branch=" +
                    std::string(bmode == nn::BranchMode::any_page ? "any" : "ckpt") +
                    "/slots=" + std::to_string(max_slots);

                {
                    engine::KvPool pool(make_kv_pool_cfg(fmt, bmode, max_slots, 1024, 64, 4));

                    const auto turn1 = make_seq(k_turn1_tokens, 1000);
                    const int32_t s1 = pool.admit_slot(1, {}, k_turn1_pages, 0);
                    log.check(s1 >= 0, "inv6_turn1_admit", tag + ": admit failed");
                    if (s1 < 0) continue;

                    const engine::SealStats seal_res =
                        pool.seal_pages(s1, turn1, {}, false);
                    const int expected_sealed_pages =
                        sealed ? (k_turn1_tokens - kv::k_seal_eff_tail_tokens) / k_page_tokens
                               : k_turn1_pages;
                    log.check(seal_res.newly_sealed_pages == expected_sealed_pages,
                              "inv6_seal_tail_exact",
                              tag + ": sealed=" + std::to_string(seal_res.newly_sealed_pages) +
                                  " != expected=" + std::to_string(expected_sealed_pages));

                    const engine::CheckpointAttach ck = pool.attach_checkpoint(s1, turn1, {}, false);
                    log.check(ck.checkpoint_slot >= 0, "inv6_attach_ckpt",
                              tag + ": attach_checkpoint failed");
                    if (sealed) {
                        log.check(static_cast<int>(ck.tail_src_pages.size()) == k_seal_tail_pages &&
                                      static_cast<int>(ck.tail_dst_pages.size()) == k_seal_tail_pages,
                                  "inv6_seal_tail_copy",
                                  tag + ": tail copy pages=" +
                                      std::to_string(ck.tail_src_pages.size()) +
                                      " != " + std::to_string(k_seal_tail_pages));
                    }
                    pool.release_slot(s1);
                    pool.verify_invariants();

                    auto turn2 = turn1;
                    for (int k = 0; k < 32; ++k) turn2.push_back(90000 + k);
                    const engine::PrefixMatch m2 = pool.match_prefix(turn2);
                    const double reuse_pct =
                        100.0 * static_cast<double>(m2.reused_tokens) /
                        static_cast<double>(k_turn1_tokens);
                    log.check(m2.reused_tokens >= 4064 && reuse_pct >= 99.0, "inv6_2turn_reuse",
                              tag + ": reused=" + std::to_string(m2.reused_tokens) + "/" +
                                  std::to_string(k_turn1_tokens) + " (" +
                                  std::to_string(reuse_pct) + "%) < 99%");
                    pool.verify_invariants();
                }

                if (max_slots >= 4) {
                    engine::KvPool pool(make_kv_pool_cfg(fmt, bmode, max_slots, 1024, 64, 4));

                    constexpr int k_shared_toks = 2048;
                    constexpr int k_shared_pages = k_shared_toks / k_page_tokens;
                    const auto shared = make_seq(k_shared_toks, 2000);
                    const int32_t s0 = pool.admit_slot(1, {}, k_shared_pages, 0);
                    log.check(s0 >= 0, "inv6_branch_seed", tag + ": seed admit failed");
                    (void)pool.seal_pages(s0, shared, {}, false);
                    const auto ck0 = pool.attach_checkpoint(s0, shared, {}, false);
                    log.check(ck0.checkpoint_slot >= 0, "inv6_branch_seed",
                              tag + ": seed checkpoint failed");
                    pool.release_slot(s0);

                    auto q1 = shared;
                    auto q2 = shared;
                    for (int k = 0; k < 32; ++k) {
                        q1.push_back(30000 + k);
                        q2.push_back(40000 + k);
                    }
                    const engine::PrefixMatch m1 = pool.match_prefix(q1);
                    const engine::PrefixMatch m2 = pool.match_prefix(q2);
                    log.check(m1.reused_tokens == k_shared_toks && m2.reused_tokens == k_shared_toks,
                              "inv6_branch_reuse",
                              tag + ": child match reused (" + std::to_string(m1.reused_tokens) +
                                  ", " + std::to_string(m2.reused_tokens) + ") != " +
                                  std::to_string(k_shared_toks));

                    const int32_t c1 = pool.admit_slot(2, m1, 2, 0);
                    const int32_t c2 = pool.admit_slot(3, m2, 2, 0);
                    log.check(c1 >= 0 && c2 >= 0, "inv6_branch_admit",
                              tag + ": concurrent child admit failed");
                    if (c1 >= 0 && c2 >= 0) {
                        const auto p1 = pool.slot_pages(c1);
                        const auto p2 = pool.slot_pages(c2);
                        const int sealed_cnt = static_cast<int>(m1.page_ids.size());
                        for (int i = 0; i < sealed_cnt; ++i) {
                            log.check(p1[static_cast<std::size_t>(i)] ==
                                          p2[static_cast<std::size_t>(i)],
                                      "inv6_branch_share", tag + ": sealed page not shared");
                            log.check(pool.page_refcount(p1[static_cast<std::size_t>(i)]) >= 2,
                                      "inv6_branch_refcount",
                                      tag + ": shared sealed page refcount < 2");
                        }
                        if (sealed) {
                            for (int i = 0; i < k_seal_tail_pages; ++i) {
                                const int32_t t1 = p1[static_cast<std::size_t>(sealed_cnt + i)];
                                const int32_t t2 = p2[static_cast<std::size_t>(sealed_cnt + i)];
                                log.check(t1 != t2, "inv6_branch_tail_disjoint",
                                          tag + ": sealed tail page aliased between children");
                                log.check(pool.page_refcount(t1) == 1 &&
                                              pool.page_refcount(t2) == 1,
                                          "inv6_branch_tail_refcount",
                                          tag + ": sealed tail page refcount != 1");
                            }
                        }
                        pool.release_slot(c1);
                        pool.release_slot(c2);
                    }
                    pool.verify_invariants();
                }

                {
                    engine::KvPool pool(make_kv_pool_cfg(fmt, bmode, std::max(2, max_slots), 160, 16, 3));

                    const auto pc = make_seq(1024, 5000);
                    const std::span<const int32_t> parent_p(pc.data(), 512);
                    const int32_t sp = pool.admit_slot(10, {}, 64, 0);
                    log.check(sp >= 0, "inv6_ancestor_admit", tag + ": parent+child admit failed");
                    if (sp >= 0) {
                        (void)pool.seal_pages(sp, parent_p, {}, false);
                        const auto ck_p = pool.attach_checkpoint(sp, parent_p, {}, false);
                        log.check(ck_p.checkpoint_slot >= 0, "inv6_ancestor_ckpt_p",
                                  tag + ": parent ckpt failed");
                        (void)pool.seal_pages(sp, pc, {}, false);
                        const auto ck_pc = pool.attach_checkpoint(sp, pc, {}, false);
                        log.check(ck_pc.checkpoint_slot >= 0, "inv6_ancestor_ckpt_pc",
                                  tag + ": child ckpt failed");
                        log.check(!ck_pc.evicted.has_value(), "inv6_ancestor_no_evict_parent",
                                  tag + ": newer child checkpoint evicted parent checkpoint");
                        pool.verify_invariants();

                        for (int r = 0; r < 3; ++r) {
                            const int32_t su = pool.admit_slot(static_cast<uint64_t>(20 + r), {}, 32,
                                                               0);
                            if (su >= 0) {
                                const auto unrel = make_seq(512, 70000 + r * 1000);
                                (void)pool.seal_pages(su, unrel, {}, false);
                                pool.verify_invariants();
                                pool.release_slot(su);
                            }
                        }

                        auto probe_pc = pc;
                        probe_pc.push_back(99999);
                        const engine::PrefixMatch m_anc = pool.match_prefix(probe_pc);
                        log.check(m_anc.reused_tokens >= 512, "inv6_ancestor_preserved",
                                  tag + ": ancestor prefix lost while child live (reused=" +
                                      std::to_string(m_anc.reused_tokens) + ")");
                        pool.release_slot(sp);
                        pool.verify_invariants();
                    }
                }

                {
                    engine::KvPool pool(make_kv_pool_cfg(fmt, bmode, std::max(2, max_slots), 256, 32, 2));
                    const int initial_free = pool.stats().free_pages;

                    const auto p512 = make_seq(512, 8000);
                    const int32_t s_seed = pool.admit_slot(100, {}, 32, 0);
                    log.check(s_seed >= 0, "inv6_tier_fault", tag + ": tier seed admit failed");
                    if (s_seed >= 0) {
                        (void)pool.seal_pages(s_seed, p512, {}, false);
                        (void)pool.attach_checkpoint(s_seed, p512, {}, false);
                        log.check(pool.attach_tier_entry(p512, {}, 0, 4242ULL), "inv6_tier_fault",
                                  tag + ": attach_tier_entry failed");
                        pool.release_slot(s_seed);
                    }

                    (void)pool.evict_cached_above(0);
                    auto q_cold = p512;
                    q_cold.push_back(77);
                    const engine::PrefixMatch m_cold = pool.match_prefix(q_cold);
                    log.check(m_cold.tier_store_id == 4242ULL && m_cold.reused_tokens == 512,
                              "inv6_tier_cold_hit",
                              tag + ": expected cold tier hit (id=4242, reused=512), got id=" +
                                  std::to_string(m_cold.tier_store_id) +
                                  " reused=" + std::to_string(m_cold.reused_tokens));

                    const int32_t s_restore = pool.admit_slot(101, {}, 32, 0);
                    const int32_t s_peer = pool.admit_slot(102, {}, 16, 0);
                    log.check(s_restore >= 0 && s_peer >= 0, "inv6_tier_fault",
                              tag + ": restore/peer admit failed");
                    if (s_peer >= 0) {
                        const auto pre = pool.preempt_slot(s_peer);
                        log.check(pre.has_value(), "inv6_tier_fault",
                                  tag + ": preempt_slot failed during restore abort");
                    }
                    if (s_restore >= 0) {
                        pool.release_slot(s_restore);
                    }
                    pool.detach_tier_entry(4242ULL);
                    (void)pool.evict_cached_above(0);
                    pool.verify_invariants();

                    const engine::KvPoolStats st = pool.stats();
                    log.check(st.active_slots == 0 && st.active_pages == 0 &&
                                  st.cached_unpinned_pages == 0 && st.checkpoint_slots_used == 0 &&
                                  st.free_pages == initial_free,
                              "inv6_tier_zero_leak",
                              tag + ": leaked resources after fault-injected restore (active_slots=" +
                                  std::to_string(st.active_slots) +
                                  ", active_pages=" + std::to_string(st.active_pages) +
                                  ", cached=" + std::to_string(st.cached_unpinned_pages) +
                                  ", ckpt_used=" + std::to_string(st.checkpoint_slots_used) +
                                  ", free=" + std::to_string(st.free_pages) + "/" +
                                  std::to_string(initial_free) + ")");
                }
            }
        }

        testing::PoolCase solo_in{};
        solo_in.spec = make_qwen4_batch_spec();
        solo_in.draft_caps = spec::SlotCaps{8, 0, 10 * k_mib};
        solo_in.requested_max_batch_slots = 1;
        solo_in.target_ctx_tokens = 65536;
        solo_in.free_vram_bytes = 3584 * k_mib;
        solo_in.vram_reserve_bytes = (550 + 384) * k_mib;
        solo_in.host_ram_available_bytes = 32 * k_gib;
        solo_in.kv_grow = true;
        const auto solo_plan = testing::resolve(solo_in);

        engine::KvPool coupled_pool(make_kv_pool_cfg(fmt, nn::BranchMode::checkpointed,
                                             solo_plan.max_slots, 1024, 64,
                                             solo_plan.checkpoint_slots));

        const auto turn1 = make_seq(k_turn1_tokens, 6000);
        const int32_t s1 = coupled_pool.admit_slot(1, {}, k_turn1_pages, 0);
        log.check(s1 >= 0, "inv6_coupled_solo_plan_reuse",
                  "kv=" + std::string(fmt_name) + ": solo coupled admit failed");
        if (s1 >= 0) {
            (void)coupled_pool.seal_pages(s1, turn1, {}, false);
            (void)coupled_pool.attach_checkpoint(s1, turn1, {}, false);
            coupled_pool.release_slot(s1);
        }
        auto turn2 = turn1;
        for (int k = 0; k < 32; ++k) turn2.push_back(99000 + k);
        const engine::PrefixMatch m2 = coupled_pool.match_prefix(turn2);
        const double pct =
            100.0 * static_cast<double>(m2.reused_tokens) / static_cast<double>(k_turn1_tokens);
        log.check(m2.reused_tokens >= 4064 && pct >= 99.0, "inv6_coupled_solo_plan_reuse",
                  "kv=" + std::string(fmt_name) + " (engine::pool solo ckpt_slots=" +
                      std::to_string(solo_plan.checkpoint_slots) + "): 2-turn reused=" +
                      std::to_string(m2.reused_tokens) + "/" + std::to_string(k_turn1_tokens) +
                      " (" + std::to_string(pct) + "%) < 99%");
    }
}

}  // namespace

int main() {
    return seppia::test::run("release_matrix", [] {
        test::TempDir tmp("seppia_release_matrix");
        const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
        const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                          {16, 16}, dummy_embed};
        weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));

        const std::vector<BuiltFixture> fixtures = build_all_fixtures(tmp.path());
        SEPPIA_TEST_EQ(fixtures.size(), std::size_t{20});

        CheckLog log;
        test_invariant1_combinatorial_conservation(log, fixtures);
        test_invariant2_feasibility_contract(log, fixtures);
        test_ampere_seal3_host_ple(log, fixtures);
        test_invariant3_resident_moe_slot_floors(log, fixtures);
        test_invariant4_dflash2_workspace_cap(log);
        test_invariant5_plan_pool_slots_and_checkpoints(log);
        test_invariant6_kvpool_all12_lifecycle(log);

        std::printf("release_matrix: executed %zu coupled invariant checks, %zu failures\n",
                    log.total_checks, log.failures.size());
        for (const auto& f : log.failures) {
            std::fprintf(stderr, "  [RED][%s] %s\n", f.section.c_str(), f.message.c_str());
        }
        SEPPIA_TEST_EQ(log.failures.size(), std::size_t{0});
    });
}
