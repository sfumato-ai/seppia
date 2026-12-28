#include "mem/admission.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "gpu_support.h"
#include "models/common/kv_resident.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace seppia;

bool has_perf_note(std::string_view tag) {
    for (const auto& [name, count] : perf::state().snapshot_notes()) {
        if (name == tag && count > 0) return true;
    }
    return false;
}

model::KvResidentConfig make_test_config(std::span<const model::KvResidentPlaneSpec> planes) {
    return model::KvResidentConfig{
        .num_layers = static_cast<int>(planes.size()),
        .max_pages = model::k_kv_resident_slab_pages,
        .resident_pages = 1024,
        .initial_pages = model::k_kv_resident_slab_pages,
        .max_active_slots = 1,
        .sparse_block_tokens = 4,
        .max_selected_blocks_per_row = 64,
        .max_step_rows = 4,
        .prefill_stage_pages = 16,
        .planes = planes,
        .headroom_bytes = 0,
    };
}

void verify_uva_roundtrip(std::byte* host_ptr, std::uint64_t device_addr, std::size_t bytes) {
    SEPPIA_TEST_CHECK(host_ptr != nullptr);
    SEPPIA_TEST_CHECK(device_addr != 0);
    constexpr std::size_t k_probe_bytes = 4096;
    SEPPIA_TEST_CHECK(bytes >= k_probe_bytes);

    std::vector<std::byte> pattern(k_probe_bytes);
    for (std::size_t i = 0; i < k_probe_bytes; ++i) {
        pattern[i] = static_cast<std::byte>((i * 131u + 29u) & 0xFFu);
    }
    std::memcpy(host_ptr, pattern.data(), k_probe_bytes);

    cuda::DeviceBuffer dev_buf(k_probe_bytes);
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    CUDA_CHECK(cudaMemcpyAsync(dev_buf.data(), reinterpret_cast<const void*>(device_addr),
                               k_probe_bytes, cudaMemcpyDeviceToDevice, stream.get()));
    std::vector<std::byte> readback(k_probe_bytes, std::byte{0});
    CUDA_CHECK(cudaMemcpyAsync(readback.data(), dev_buf.data(), k_probe_bytes, cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());
    SEPPIA_TEST_CHECK(std::memcmp(readback.data(), pattern.data(), k_probe_bytes) == 0);
}

void test_case1_wsl2_pinned_slab_happy_path() {
    test::VramScope vram;
    perf::state().reset();
    const std::array<model::KvResidentPlaneSpec, 1> planes{
        model::KvResidentPlaneSpec{4096, 4096, 0},
    };
    const model::KvResidentConfig cfg = make_test_config(planes);

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        model::KvResident res;
        res.init(cfg, stream.get());
        SEPPIA_TEST_CHECK(res.is_active());
        SEPPIA_TEST_CHECK(res.uses_pinned_slabs());
        SEPPIA_TEST_CHECK(!has_perf_note("kv_resident_wsl_mapped_fallback"));

        const std::array<int32_t, 2> page_ids{0, 1};
        const std::size_t total_bytes = res.host_pages_bytes(page_ids);
        SEPPIA_TEST_EQ(total_bytes, std::size_t{2} * 8192u);
        std::vector<std::byte> src(total_bytes);
        for (std::size_t i = 0; i < total_bytes; ++i) {
            src[i] = static_cast<std::byte>((i * 73u + 11u) & 0xFFu);
        }
        res.unpack_host_pages(page_ids, 0, total_bytes, src.data(), stream.get());
        std::vector<std::byte> dst(total_bytes, std::byte{0});
        res.pack_host_pages(page_ids, 0, total_bytes, dst.data());
        SEPPIA_TEST_CHECK(std::memcmp(dst.data(), src.data(), total_bytes) == 0);

        std::vector<models::detail::KvSlabStorage> direct_slabs;
        const model::KvSlab slab =
            models::detail::alloc_wsl_kv_slab(std::size_t{2} << 20, 0, direct_slabs);
        SEPPIA_TEST_EQ(direct_slabs.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(std::holds_alternative<cuda::PinnedHost>(direct_slabs[0]));
        verify_uva_roundtrip(slab.host_ptr, slab.device_addr, slab.bytes);
        direct_slabs.clear();

        res.release();
    }

    cuda::memory_ledger().verify();
    vram.check_clean("case1_wsl2_pinned_slab_happy_path");
}

void test_case2_k_pin_quota_exhaustion_throws_without_false_fallback() {
    test::VramScope vram;
    perf::state().reset();
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");

    const std::array<model::KvResidentPlaneSpec, 1> planes{
        model::KvResidentPlaneSpec{4096, 4096, 0},
    };
    const model::KvResidentConfig cfg = make_test_config(planes);

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        model::KvResident res;
        SEPPIA_TEST_THROWS(res.init(cfg, stream.get()), admission::Exhausted);
        SEPPIA_TEST_CHECK(!res.is_active());
        SEPPIA_TEST_CHECK(!res.uses_pinned_slabs());
    }

    SEPPIA_TEST_CHECK(!has_perf_note("kv_resident_wsl_mapped_fallback"));
    cuda::memory_ledger().verify();
    vram.check_clean("case2_k_pin_quota_exhaustion");
}

void test_case3_fallback_seam_and_no_double_charge() {
    test::VramScope vram;
    constexpr std::size_t k_slab_bytes = std::size_t{2} << 20;
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "2");

    {
        perf::state().reset();
        std::vector<models::detail::KvSlabStorage> slabs;
        const model::KvSlab slab = models::detail::alloc_wsl_kv_slab(
            k_slab_bytes, 0, slabs,
            [](std::size_t, std::size_t, std::string* err) -> std::optional<cuda::PinnedHost> {
                if (err) *err = "simulated PinUnavailable";
                return std::nullopt;
            });
        SEPPIA_TEST_EQ(slabs.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(std::holds_alternative<cuda::MappedHost>(slabs[0]));
        verify_uva_roundtrip(slab.host_ptr, slab.device_addr, slab.bytes);
        SEPPIA_TEST_CHECK(has_perf_note("kv_resident_wsl_mapped_fallback"));
        slabs.clear();
        cuda::memory_ledger().verify();
    }

    {
        perf::state().reset();
        std::vector<models::detail::KvSlabStorage> slabs;
        const model::KvSlab slab = models::detail::alloc_wsl_kv_slab(
            k_slab_bytes, 0, slabs,
            [](std::size_t bytes, std::size_t headroom,
               std::string* err) -> std::optional<cuda::PinnedHost> {
                auto host = cuda::PinnedHost::unpinned(bytes);
                const std::size_t pg = os::page_size_bytes();
                const bool ok = host.pin(pg, bytes - pg, headroom, nullptr, err);
                SEPPIA_TEST_CHECK(ok);
                SEPPIA_TEST_CHECK(host.is_pinned());
                SEPPIA_TEST_CHECK(host.device_ptr() == nullptr);
                return host;
            });
        SEPPIA_TEST_EQ(slabs.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(std::holds_alternative<cuda::MappedHost>(slabs[0]));
        verify_uva_roundtrip(slab.host_ptr, slab.device_addr, slab.bytes);
        SEPPIA_TEST_CHECK(has_perf_note("kv_resident_wsl_mapped_fallback"));
        slabs.clear();
        cuda::memory_ledger().verify();
    }

    vram.check_clean("case3_fallback_seam_and_no_double_charge");
}

void test_case4_max_headroom_no_wraparound_or_overflow() {
    test::VramScope vram;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const std::array<model::KvResidentPlaneSpec, 1> planes{
        model::KvResidentPlaneSpec{4096, 4096, 0},
    };

    for (std::size_t huge_headroom : {k_max, k_max - 1024}) {
        model::KvResidentConfig cfg = make_test_config(planes);
        cfg.headroom_bytes = huge_headroom;
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        model::KvResident res;
        bool threw_runtime = false;
        bool threw_overflow = false;
        try {
            res.init(cfg, stream.get());
        } catch (const std::overflow_error&) {
            threw_overflow = true;
        } catch (const std::runtime_error&) {
            threw_runtime = true;
        }
        SEPPIA_TEST_CHECK(!threw_overflow);
        SEPPIA_TEST_CHECK(threw_runtime);
        SEPPIA_TEST_CHECK(!res.is_active());
        SEPPIA_TEST_CHECK(!res.uses_pinned_slabs());
        cuda::memory_ledger().verify();
    }

    {
        std::vector<models::detail::KvSlabStorage> slabs;
        bool threw_exhausted = false;
        bool threw_overflow = false;
        try {
            (void)models::detail::alloc_wsl_kv_slab(std::size_t{2} << 20, k_max, slabs);
        } catch (const std::overflow_error&) {
            threw_overflow = true;
        } catch (const admission::Exhausted&) {
            threw_exhausted = true;
        }
        SEPPIA_TEST_CHECK(!threw_overflow);
        SEPPIA_TEST_CHECK(threw_exhausted);
        SEPPIA_TEST_CHECK(slabs.empty());
        cuda::memory_ledger().verify();
    }

    vram.check_clean("case4_max_headroom_no_wraparound_or_overflow");
}

void test_case5_fault_injection_chunk3_rollback() {
    test::VramScope vram;
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    const std::array<model::KvResidentPlaneSpec, 2> planes{{
        {1024, 1024, 64},
        {1024, 512, 0},
    }};
    model::KvResidentConfig cfg = make_test_config(planes);
    cfg.max_pages = 2048;
    cfg.initial_pages = model::k_kv_resident_slab_pages;

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        model::KvResident res;
        res.init(cfg, stream.get());
        SEPPIA_TEST_EQ(res.slab_count(), 1);
        const std::size_t pinned_after_slab0 = cuda::PinnedHost::total_pinned_bytes();
        SEPPIA_TEST_CHECK(pinned_after_slab0 > pinned_before);

        const std::array<int32_t, 1> pid17{17};
        const std::size_t pbytes = res.host_pages_bytes(pid17);
        std::vector<std::byte> sentinel(pbytes, std::byte{0x5A});
        res.unpack_host_pages(pid17, 0, pbytes, sentinel.data(), stream.get());

        res.set_fail_slab_index_for_test(2);
        SEPPIA_TEST_THROWS(res.ensure_pages(2048, stream.get()), std::runtime_error);
        SEPPIA_TEST_EQ(res.slab_count(), 1);
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_after_slab0);

        std::vector<std::byte> readback(pbytes, std::byte{0});
        res.pack_host_pages(pid17, 0, pbytes, readback.data());
        SEPPIA_TEST_CHECK(readback == sentinel);

        res.set_fail_slab_index_for_test(-1);
        res.ensure_pages(1536, stream.get());
        SEPPIA_TEST_EQ(res.slab_count(), 3);

        res.release();
    }

    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
    vram.check_clean("case5_fault_injection_chunk3_rollback");
}

}  // namespace

int main() {
    seppia::os::set_env("SEPPIA_SIMULATE_WSL2", "1");
    if (!seppia::test::require_gpu()) return 77;
    return seppia::test::run("models_kv_resident_wsl2", [] {
        SEPPIA_TEST_CHECK(seppia::os::is_wsl());
        test_case1_wsl2_pinned_slab_happy_path();
        test_case2_k_pin_quota_exhaustion_throws_without_false_fallback();
        test_case3_fallback_seam_and_no_double_charge();
        test_case4_max_headroom_no_wraparound_or_overflow();
        test_case5_fault_injection_chunk3_rollback();
    });
}
