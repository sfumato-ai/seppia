#include "weights/io/checkpoint.h"
#include "weights/io/safetensors.h"
#include "mem/layout.h"
#include "mem/solver.h"
#include "models/common/registry.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/probe.h"
#include "plan_fixtures.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;
using test_fixtures::k_gib;
using test_fixtures::k_kib;
using test_fixtures::k_mib;

gpu::ModelFootprint make_moe_with_ple_footprint(bool supports_nvme_experts,
                                                std::size_t ple_bytes,
                                                std::size_t expert_slab_kib = 2400) {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 3200 * k_mib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 256 * k_mib;
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill = gpu::WorkingSet{256 * k_mib};
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.aux_mmap_bytes = ple_bytes;
    fp.aux_pinned_ram_bytes = q4::k_qwen4_base_pinned_ram_bytes;
    fp.supports_ple_ram = true;
    fp.supports_embed_host = true;
    fp.supports_nvme_experts = supports_nvme_experts;
    fp.supports_tier_parking = true;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::fp8;
    }
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.moe_layers.reserve(40);
    for (int l = 0; l < 40; ++l) {
        fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = expert_slab_kib * k_kib,
            .size_class_id = 0,
        });
    }
    return fp;
}

void test_host_pin_priority_tiered_and_untiered() {
    const std::array<gpu::DeviceSnapshot, 1> dev24{test_fixtures::make_dev_gib(0, 24, 23)};

    for (bool supports_nvme : {true, false}) {
        const gpu::ModelFootprint fp = make_moe_with_ple_footprint(supports_nvme, 11 * k_gib);
        const gpu::HostSnapshot host_tight = test_fixtures::make_host(64, 22);

        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.ple_io = PleIoPreference::auto_pick;
        req.kv_host_mode = tier::HostMode::auto_size;

        const gpu::MemoryPlan plan = gpu::plan_memory(dev24, host_tight, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::ram);
        SEPPIA_TEST_CHECK(plan.selected.preference.has_pinned_host_table);
        SEPPIA_TEST_CHECK(!plan.selected.preference.downgraded_host_table_mmap);
        SEPPIA_TEST_CHECK(plan.has_spilled_experts);

        const gpu::HostSnapshot host_ample = test_fixtures::make_host(128, 96);
        const gpu::MemoryPlan plan_ample = gpu::plan_memory(dev24, host_ample, fp, req);
        SEPPIA_TEST_CHECK(plan_ample.is_feasible);
        SEPPIA_TEST_EQ(plan_ample.resolved_ple_io, PleIoPreference::ram);
        SEPPIA_TEST_CHECK(plan.host_kv_budget_bytes <= plan_ample.host_kv_budget_bytes);

        gpu::PlanRequest req_explicit_mmap = req;
        req_explicit_mmap.ple_io = PleIoPreference::mmap;
        const gpu::MemoryPlan plan_mmap_explicit =
            gpu::plan_memory(dev24, host_tight, fp, req_explicit_mmap);
        SEPPIA_TEST_CHECK(plan_mmap_explicit.is_feasible);
        SEPPIA_TEST_EQ(plan_mmap_explicit.resolved_ple_io, PleIoPreference::mmap);
        SEPPIA_TEST_CHECK(!plan_mmap_explicit.selected.preference.has_pinned_host_table);
        SEPPIA_TEST_CHECK(!plan_mmap_explicit.selected.preference.downgraded_host_table_mmap);
    }

    {
        const std::array<gpu::DeviceSnapshot, 1> dev12{test_fixtures::make_dev_gib(0, 12, 12)};
        const gpu::ModelFootprint fp = make_moe_with_ple_footprint(false, 11 * k_gib, 1400);
        const gpu::HostSnapshot host_impossible_ple = test_fixtures::make_host(64, 14);

        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.ple_io = PleIoPreference::auto_pick;

        const gpu::MemoryPlan plan = gpu::plan_memory(dev12, host_impossible_ple, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::mmap);
        SEPPIA_TEST_CHECK(!plan.selected.preference.has_pinned_host_table);
        SEPPIA_TEST_CHECK(plan.selected.preference.downgraded_host_table_mmap);
    }
}

void test_wsl2_half_pin_cap_preserves_ple_ram() {
    const std::array<gpu::DeviceSnapshot, 1> dev24{test_fixtures::make_dev_gib(0, 24, 23)};

    for (bool supports_nvme : {true, false}) {
        const gpu::ModelFootprint fp = make_moe_with_ple_footprint(supports_nvme, 11 * k_gib);
        gpu::HostSnapshot wsl2 = test_fixtures::make_host(48, 36);
        wsl2.is_wddm_host = true;
        wsl2.platform_pin_budget_bytes = 20 * k_gib;

        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.ple_io = PleIoPreference::auto_pick;
        req.kv_host_mode = tier::HostMode::auto_size;

        const gpu::MemoryPlan plan = gpu::plan_memory(dev24, wsl2, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::ram);
        SEPPIA_TEST_CHECK(plan.selected.preference.has_pinned_host_table);
        SEPPIA_TEST_CHECK(!plan.selected.preference.downgraded_host_table_mmap);
        SEPPIA_TEST_CHECK(plan.host_kv_budget_bytes == 0u ||
                          plan.host_kv_budget_bytes < 4 * k_gib);
    }
}

void test_outranks_host_table_priority_and_non_regression() {
    gpu::Choice base{};
    base.preference.ctx_tokens = 65536;
    base.preference.profile_order = 0;
    base.preference.working_set_order = 0;
    base.preference.tier_order = 0;
    base.capacity.is_fully_resident = false;
    base.capacity.resident_experts = 5000;
    base.capacity.min_cached_slots = 16;

    gpu::Choice with_uva = base;
    with_uva.preference.has_pinned_host_table = true;
    with_uva.preference.tier_order = 0;

    gpu::Choice without_uva = base;
    without_uva.preference.has_pinned_host_table = false;
    without_uva.preference.tier_order = 0;

    SEPPIA_TEST_CHECK(gpu::outranks(with_uva, without_uva));
    SEPPIA_TEST_CHECK(!gpu::outranks(without_uva, with_uva));

    gpu::Choice fully_resident_no_uva = without_uva;
    fully_resident_no_uva.capacity.is_fully_resident = true;
    SEPPIA_TEST_CHECK(gpu::outranks(fully_resident_no_uva, with_uva));
    SEPPIA_TEST_CHECK(!gpu::outranks(with_uva, fully_resident_no_uva));

    gpu::Choice longer_ctx_no_uva = without_uva;
    longer_ctx_no_uva.preference.ctx_tokens = 131072;
    SEPPIA_TEST_CHECK(gpu::outranks(longer_ctx_no_uva, with_uva));
    SEPPIA_TEST_CHECK(!gpu::outranks(with_uva, longer_ctx_no_uva));

    gpu::Choice better_profile_no_uva = without_uva;
    gpu::Choice worse_profile_uva = with_uva;
    worse_profile_uva.preference.profile_order = 1;
    SEPPIA_TEST_CHECK(gpu::outranks(better_profile_no_uva, worse_profile_uva));
    SEPPIA_TEST_CHECK(!gpu::outranks(worse_profile_uva, better_profile_no_uva));
}

void test_probe_footprint_pure_host_determinism() {
    ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    cfg.ple_layer_idx = 1;
    cfg.ple_embed_dim = q4::k_ple_embed_dim;

    models::FootprintProbeInput in{};
    in.config = cfg;
    in.profile.prefill_chunk_tokens = 16384;
    in.profile.precision.kv = kv::Format::fp8;
    in.facts.cc_major = 8;
    in.facts.cc_minor = 9;
    in.facts.has_fp8 = true;
    in.facts.vram_bytes = 96u * k_gib;
    in.host = test_fixtures::make_host(128, 96);

    const gpu::ModelFootprint fp_ample_a = q4::family().probe_footprint(in);
    const gpu::ModelFootprint fp_ample_b = q4::family().probe_footprint(in);
    SEPPIA_TEST_EQ(fp_ample_a.decode_scratch_bytes, fp_ample_b.decode_scratch_bytes);
    SEPPIA_TEST_EQ(fp_ample_a.aux_pinned_ram_bytes, fp_ample_b.aux_pinned_ram_bytes);
    SEPPIA_TEST_CHECK(fp_ample_a.aux_pinned_ram_bytes > q4::k_qwen4_base_pinned_ram_bytes);

    models::FootprintProbeInput in_tight_host = in;
    gpu::HostSnapshot tight_host = test_fixtures::make_host(8, 2);
    tight_host.mem.available_bytes = 1u * k_gib + 16u * k_mib;
    tight_host.mem.commit_available_bytes = tight_host.mem.available_bytes;
    tight_host.pin_headroom_bytes = 1u * k_gib;
    in_tight_host.host = tight_host;
    const gpu::ModelFootprint fp_tight_host = q4::family().probe_footprint(in_tight_host);
    SEPPIA_TEST_CHECK(fp_tight_host.decode_scratch_bytes < fp_ample_a.decode_scratch_bytes);
    SEPPIA_TEST_CHECK(fp_tight_host.aux_pinned_ram_bytes < fp_ample_a.aux_pinned_ram_bytes);
    SEPPIA_TEST_CHECK(fp_tight_host.aux_pinned_ram_bytes >= q4::k_qwen4_base_pinned_ram_bytes);

    models::FootprintProbeInput in_budget24 = in;
    in_budget24.vram_budget_bytes = 24u * k_gib;
    models::FootprintProbeInput in_vram24 = in;
    in_vram24.facts.vram_bytes = 24u * k_gib;
    const gpu::ModelFootprint fp_budget24 = q4::family().probe_footprint(in_budget24);
    const gpu::ModelFootprint fp_vram24 = q4::family().probe_footprint(in_vram24);
    SEPPIA_TEST_EQ(fp_budget24.decode_scratch_bytes, fp_vram24.decode_scratch_bytes);
    SEPPIA_TEST_EQ(fp_budget24.aux_pinned_ram_bytes, fp_vram24.aux_pinned_ram_bytes);
    SEPPIA_TEST_CHECK(fp_budget24.decode_scratch_bytes < fp_ample_a.decode_scratch_bytes);

    test::TempDir tmp("seppia_ple_pin_priority_probe");
    const std::filesystem::path st_path = tmp.child("ple_probe.safetensors");
    const std::vector<std::byte> ple_payload(std::size_t{16} * 128u * sizeof(uint16_t),
                                             std::byte{0});
    const weights::safetensors::WriteTensor wt{
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
        weights::Storage::bf16,
        {16, 128},
        ple_payload};
    weights::safetensors::write_file(st_path, std::span(&wt, 1));

    models::FootprintProbeInput in_small_chunk = in;
    in_small_chunk.model_path = st_path;
    in_small_chunk.profile.prefill_chunk_tokens = 128;
    const gpu::ModelFootprint fp_small_chunk = q4::family().probe_footprint(in_small_chunk);
    SEPPIA_TEST_CHECK(fp_small_chunk.supports_ple_ram);
    SEPPIA_TEST_CHECK(fp_small_chunk.aux_mmap_bytes > 0u);
    SEPPIA_TEST_EQ(fp_small_chunk.aux_pinned_ram_bytes, q4::k_qwen4_base_pinned_ram_bytes);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_ple_pin_priority", [] {
        test_host_pin_priority_tiered_and_untiered();
        test_wsl2_half_pin_cap_preserves_ple_ram();
        test_outranks_host_table_priority_and_non_regression();
        test_probe_footprint_pure_host_determinism();
    });
}
