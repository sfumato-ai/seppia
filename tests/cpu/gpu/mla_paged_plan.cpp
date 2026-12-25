#include "core/math.h"
#include "gpu/layout.h"
#include "seppia/gpu.h"
#include "models/common/kv_resident_host.h"
#include "models/common/registry.h"
#include "models/deepseek/probe.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::deepseek;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr std::size_t k_vmm_gran = std::size_t{2} << 20;

gpu::DeviceSnapshot make_dev(int id, std::size_t total_gib, std::size_t free_gib) {
    gpu::DeviceSnapshot d{};
    d.device_id = id;
    d.facts.cc_major = 8;
    d.facts.cc_minor = 9;
    d.facts.sms = 128;
    d.facts.vram_bytes = total_gib * k_gib;
    d.facts.l2_bytes = 72 * k_mib;
    d.facts.has_fp8 = true;
    d.facts.can_map_host_memory = true;
    d.total_vram_bytes = total_gib * k_gib;
    d.cuda_free_bytes = free_gib * k_gib;
    d.vmm_granularity_bytes = k_vmm_gran;
    return d;
}

gpu::HostSnapshot make_host(std::size_t ram_gib, std::size_t avail_gib, std::size_t pin_gib) {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = ram_gib * k_gib;
    h.mem.available_bytes = avail_gib * k_gib;
    h.mem.commit_available_bytes = avail_gib * k_gib;
    h.pin_limit_bytes = pin_gib * k_gib;
    h.pin_headroom_bytes = 2 * k_gib;
    h.page_bytes = 4096;
    h.usable_physical_cores = 16;
    return h;
}

gpu::ModelFootprint probe_deepseek(const std::filesystem::path& dir, const ModelConfig& cfg) {
    models::DetectedModel det{};
    det.family = models::ArchFamily::deepseek;
    det.config = cfg;
    models::FootprintProbeInput in{};
    in.model_path = dir;
    in.config = cfg;
    in.profile = gpu::pick(make_dev(0, 96, 94).facts, gpu::Preset::auto_pick, {}, cfg);
    return models::probe_footprint(det, in);
}

void write_minimal_checkpoint(const std::filesystem::path& dir) {
    nlohmann::json j = {
        {"model_type", "deepseek_v41"},
        {"hidden_size", 5120},
        {"num_hidden_layers", 40},
        {"vocab_size", 129280},
        {"num_routed_experts", 384},
        {"num_experts_per_tok", 6},
        {"hc_count", 4},
        {"max_position_embeddings", 1048576},
    };
    test::write_text_file(dir / "config.json", j.dump());
    std::ofstream sf(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
    const uint64_t hlen = 2;
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write("{}", 2);
}

void test_vmm_option_a_footprint_and_m2_fields() {
    test::TempDir tmp("seppia_mla_paged_opt_a");
    write_minimal_checkpoint(tmp.path());

    const models::Family* fam = models::find_family(models::ArchFamily::deepseek);
    SEPPIA_TEST_CHECK(fam != nullptr);
    SEPPIA_TEST_CHECK(fam->caps.supports_tier_parking);
    SEPPIA_TEST_EQ(fam->caps.batch.max_slots, models::k_max_active_slots);
    SEPPIA_TEST_EQ(fam->caps.batch.recommended_max_slots, 8);
    SEPPIA_TEST_EQ(fam->caps.batch.checkpoint_slots, models::k_max_checkpoint_slots);

    const ModelConfig cfg = default_config();
    const gpu::ModelFootprint fp = probe_deepseek(tmp.path(), cfg);

    SEPPIA_TEST_EQ(fp.kv_backing, gpu::KvBacking::vmm);
    SEPPIA_TEST_CHECK(fp.supports_kv_grow());
    SEPPIA_TEST_CHECK(fp.supports_tier_parking);
    SEPPIA_TEST_CHECK(fp.aux_pinned_ram_bytes >= std::size_t{64} * k_mib);
    SEPPIA_TEST_CHECK(fp.kv_resident.supported);
    SEPPIA_TEST_EQ(fp.kv_resident.min_resident_pages, 1024);

    const auto& fp8 = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    const auto& bf16 = fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)];

    SEPPIA_TEST_EQ(fp8.page_tokens, 16);
    SEPPIA_TEST_EQ(bf16.page_tokens, 16);
    SEPPIA_TEST_EQ(fp8.vmm_grow_chunk_bytes, k_vmm_gran);
    SEPPIA_TEST_EQ(bf16.vmm_grow_chunk_bytes, k_vmm_gran);

    SEPPIA_TEST_CHECK(fp8.has_slot_checkpoints.has_value() && *fp8.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(bf16.has_slot_checkpoints.has_value() && *bf16.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp8.bytes_per_slot_state > 0);
    SEPPIA_TEST_CHECK(bf16.bytes_per_slot_state > fp8.bytes_per_slot_state);
    SEPPIA_TEST_CHECK(fp8.bytes_per_checkpoint > 0);
    SEPPIA_TEST_CHECK(bf16.bytes_per_checkpoint > fp8.bytes_per_checkpoint);
    SEPPIA_TEST_CHECK(fp8.bytes_per_verify_row > 0);
    SEPPIA_TEST_CHECK(bf16.bytes_per_verify_row > 0);

    for (int pages : {1, 64, 512, 4096, 65536}) {
        const std::size_t exact_fp8_kv =
            std::size_t{3} * math::align_up(static_cast<std::size_t>(pages) * 2304u, k_vmm_gran) +
            math::align_up(static_cast<std::size_t>(pages) * 4608u, k_vmm_gran);
        const std::size_t exact_bf16_kv =
            std::size_t{3} * math::align_up(static_cast<std::size_t>(pages) * 8192u, k_vmm_gran) +
            math::align_up(static_cast<std::size_t>(pages) * 16384u, k_vmm_gran);
        SEPPIA_TEST_EQ(fp8.kv_planes_extent(pages, k_vmm_gran).value(), exact_fp8_kv);
        SEPPIA_TEST_EQ(bf16.kv_planes_extent(pages, k_vmm_gran).value(), exact_bf16_kv);

        const std::size_t exact_fp8_idx =
            std::size_t{3} * math::align_up(static_cast<std::size_t>(pages) * 640u, k_vmm_gran) +
            math::align_up(static_cast<std::size_t>(pages) * 1280u, k_vmm_gran);
        SEPPIA_TEST_CHECK(fp8.index_plane_extent(pages, k_vmm_gran).value() >= exact_fp8_idx);
    }
}

void test_bounded_score_scratch_and_1m_elastic_and_kv_resident_plan() {
    test::TempDir tmp("seppia_mla_paged_plan_1m");
    write_minimal_checkpoint(tmp.path());

    ModelConfig cfg64k = default_config();
    cfg64k.max_position_embeddings = 65536;
    const gpu::ModelFootprint fp64k = probe_deepseek(tmp.path(), cfg64k);

    ModelConfig cfg = default_config();
    cfg.max_position_embeddings = 1048576;
    const gpu::ModelFootprint fp = probe_deepseek(tmp.path(), cfg);

    const std::size_t unbounded_1m =
        static_cast<std::size_t>(k_prefill_chunk_tokens) * std::size_t{1048576} * sizeof(float);
    SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes < unbounded_1m);
    SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes >= fp64k.prefill.minimum_bytes);
    SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes - fp64k.prefill.minimum_bytes <=
                      std::size_t{128} * k_mib);

    gpu::ModelFootprint plan_fp = fp;
    plan_fp.static_dense_bytes = 4 * k_gib;
    plan_fp.embed_bytes = 512 * k_mib;
    plan_fp.lm_head_bytes = 512 * k_mib;
    plan_fp.moe_layers.clear();
    plan_fp.supports_nvme_experts = false;

    const std::vector<gpu::DeviceSnapshot> devs_96g{make_dev(0, 96, 92)};
    const gpu::HostSnapshot host_big = make_host(128, 100, 96);
    {
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
        req.max_batch_slots = 8;
        req.max_decode_m = 8;
        req.kv_grow = true;
        req.pool_limits = gpu::build_pool_limits(gpu::PoolLimitsInput{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .checkpoint_slots = 4,
            .requested_max_batch_slots = 8,
        });
        const gpu::MemoryPlan mp = gpu::plan_memory(devs_96g, host_big, plan_fp, req);
        SEPPIA_TEST_CHECK(mp.is_feasible);
        SEPPIA_TEST_EQ(mp.fitted_ctx_tokens, 1048576);
        SEPPIA_TEST_CHECK(mp.kv_initial_mapped_pages < mp.kv_reserved_pages);
        SEPPIA_TEST_CHECK(mp.pool.max_slots >= 4);
    }

    const std::vector<gpu::DeviceSnapshot> devs_24g{make_dev(0, 24, 22)};
    gpu::ModelFootprint tight_fp = plan_fp;
    tight_fp.static_dense_bytes = 18 * k_gib;
    {
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::bf16;
        req.is_kv_format_explicit = true;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
        req.max_batch_slots = 4;
        req.max_decode_m = 8;
        req.kv_grow = true;
        req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const gpu::MemoryPlan mp = gpu::plan_memory(devs_24g, host_big, tight_fp, req);
        SEPPIA_TEST_CHECK(mp.is_feasible);
        SEPPIA_TEST_CHECK(mp.uses_kv_resident());
        SEPPIA_TEST_CHECK(mp.resident_pages >= 1024);
    }

    {
        const gpu::HostSnapshot host_tiny = make_host(4, 1, 0);
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::bf16;
        req.is_kv_format_explicit = true;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
        req.max_batch_slots = 4;
        req.max_decode_m = 8;
        req.kv_grow = true;
        req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        req.kv_host_mode = tier::HostMode::disabled;
        req.kv_host_budget_bytes = 0;
        const gpu::MemoryPlan mp = gpu::plan_memory(devs_24g, host_tiny, tight_fp, req);
        SEPPIA_TEST_CHECK(!mp.uses_kv_resident());
        SEPPIA_TEST_EQ(mp.host_kv_budget_bytes, std::size_t{0});
    }
}

void test_single_plane_kv_resident_mirror_core() {
    const std::array<model::KvResidentPlaneSpec, 4> planes{{
        {.k_page_stride_bytes = 2304, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 2},
        {.k_page_stride_bytes = 2304, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 2},
        {.k_page_stride_bytes = 2304, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 2},
        {.k_page_stride_bytes = 4608, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 1},
    }};
    const model::KvResidentMirrorConfig cfg{
        .slab_pages = 64,
        .max_pages = 256,
        .plane_align_bytes = 256,
    };
    const model::KvResidentMirrorLayout layout = model::compute_kv_resident_layout(cfg, planes);
    SEPPIA_TEST_EQ(layout.layers.size(), std::size_t{4});
    for (std::size_t l = 0; l < 4; ++l) {
        SEPPIA_TEST_EQ(layout.layers[l].v_page_stride_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(layout.layers[l].aux_page_stride_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(layout.layers[l].sparse_block_tokens, planes[l].sparse_block_tokens);
        SEPPIA_TEST_EQ(layout.layers[l].page_bytes(), planes[l].k_page_stride_bytes);
    }

    std::vector<std::unique_ptr<std::byte[]>> slabs;
    model::KvResidentSlabOps ops{};
    ops.reserve_pin = [](std::size_t bytes) {
        return model::KvResidentPinGrant{.bytes = bytes, .token = 1, .active = true};
    };
    ops.release_pin = [](model::KvResidentPinGrant) {};
    ops.alloc_slab = [&](std::size_t bytes) {
        auto buf = std::make_unique<std::byte[]>(bytes);
        std::byte* ptr = buf.get();
        slabs.push_back(std::move(buf));
        return model::KvResidentSlab{
            .host_ptr = ptr,
            .device_addr = static_cast<uint64_t>(slabs.size()) * 0x100000ULL,
            .bytes = bytes,
            .grant = {},
        };
    };
    ops.free_slab = [](model::KvResidentSlab& s) { s.host_ptr = nullptr; };

    model::KvResidentMirrorCore core(cfg, planes, std::move(ops));
    SEPPIA_TEST_EQ(core.ensure_pages(100), 2);
    SEPPIA_TEST_EQ(core.mapped_pages(), 128);
    SEPPIA_TEST_CHECK(core.host_k_ptr(0, 0) != nullptr);
    SEPPIA_TEST_CHECK(core.host_k_ptr(3, 99) != nullptr);
    SEPPIA_TEST_CHECK(core.host_v_ptr(0, 0) == nullptr);
    SEPPIA_TEST_CHECK(core.host_aux_ptr(0, 0) == nullptr);
    SEPPIA_TEST_CHECK(core.host_v_ptr(3, 99) == nullptr);

    const std::array<model::KvResidentPlaneSpec, 1> bad_plane{{
        {.k_page_stride_bytes = 0, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 2},
    }};
    SEPPIA_TEST_THROWS((void)model::compute_kv_resident_layout(cfg, bad_plane), std::exception);
}

void test_schedule_page_tokens_and_generalized_rollback_math() {
    Schedule s_default = Schedule::default_schedule(40);
    SEPPIA_TEST_EQ(s_default.num_kv_sources(), 4);
    SEPPIA_TEST_EQ(s_default.page_tokens(), 16);

    Schedule s_r4 = s_default;
    s_r4.compress_ratios[2] = 4;
    SEPPIA_TEST_EQ(s_r4.page_tokens(), 16);

    for (int ratio : {1, 2, 4}) {
        for (int start_pos : {0, 1, 2, 3, 14, 15, 16, 17, 31}) {
            for (int n_acc = 1; n_acc <= 5; ++n_acc) {
                const int prev_comp = start_pos / ratio;
                const RollbackCompressResult r =
                    compute_rollback_compress_state(start_pos, prev_comp, n_acc, ratio);
                const int end_pos = start_pos + n_acc;
                SEPPIA_TEST_EQ(r.compress_len, end_pos / ratio);
                SEPPIA_TEST_EQ(r.state_valid, end_pos % ratio);
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("gpu_mla_paged_plan", [] {
        test_vmm_option_a_footprint_and_m2_fields();
        test_bounded_score_scratch_and_1m_elastic_and_kv_resident_plan();
        test_single_plane_kv_resident_mirror_core();
        test_schedule_page_tokens_and_generalized_rollback_math();
    });
}
