#include "mem/admission.h"
#include "cuda/probe.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "cuda/buffer.h"
#include "weights/io/safetensors.h"
#include "cuda/stream.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "l0_harness.h"
#include "weights/host_table.h"
#include "weights/host_table_uva.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/ple.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels;

constexpr int8_t k_iq4nl_vals[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

float fp8_e4m3_to_f32_ref(uint8_t b) noexcept {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

uint16_t ref_dequant_elem_bf16(weights::Storage st, const uint8_t* bp, int off,
                               float fp8_scale) noexcept {
    auto load_u16 = [](const uint8_t* p) noexcept {
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    auto load_u32 = [](const uint8_t* p) noexcept {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    switch (st) {
        case weights::Storage::f32: {
            float v = 0.0f;
            std::memcpy(&v, bp + off * 4, sizeof(v));
            return seppia::f32_to_bf16(v);
        }
        case weights::Storage::f16:
            return seppia::f32_to_bf16(seppia::f16_to_f32(load_u16(bp + off * 2)));
        case weights::Storage::bf16:
            return load_u16(bp + off * 2);
        case weights::Storage::fp8_e4m3:
            return seppia::f32_to_bf16(fp8_e4m3_to_f32_ref(bp[off]) * fp8_scale);
        case weights::Storage::q4_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int>(nib) - 8) * d);
        }
        case weights::Storage::q4_1: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const float m = seppia::f16_to_f32(load_u16(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(std::fmaf(static_cast<float>(nib), d, m));
        }
        case weights::Storage::q5_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint32_t qh = load_u32(bp + 2);
            const uint8_t qb = bp[6 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int>(nib | xh) - 16) * d);
        }
        case weights::Storage::q5_1: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const float m = seppia::f16_to_f32(load_u16(bp + 2));
            const uint32_t qh = load_u32(bp + 4);
            const uint8_t qb = bp[8 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return seppia::f32_to_bf16(std::fmaf(static_cast<float>(nib | xh), d, m));
        }
        case weights::Storage::q8_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        }
        case weights::Storage::iq4_nl: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(static_cast<float>(k_iq4nl_vals[nib]) * d);
        }
        default:
            return 0u;
    }
}

std::vector<uint8_t> build_random_ple_table(weights::Storage st, int total_rows, int head_dim,
                                            Rng& rng) {
    const std::size_t row_bytes = *weights::storage_bytes(st, static_cast<std::size_t>(head_dim));
    const int n_blocks = head_dim / 32;
    const std::size_t blk_bytes = row_bytes / static_cast<std::size_t>(n_blocks);
    std::vector<uint8_t> raw(static_cast<std::size_t>(total_rows) * row_bytes, 0u);

    auto write_u16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); };

    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* bp = raw.data() + static_cast<std::size_t>(r) * row_bytes +
                          static_cast<std::size_t>(b) * blk_bytes;
            const float d = static_cast<float>(0.02 + 0.05 * std::fabs(rng.normal()));
            const float m = static_cast<float>(0.15 * rng.normal());
            switch (st) {
                case weights::Storage::f32:
                    for (int i = 0; i < 32; ++i) {
                        const float v = static_cast<float>(rng.normal());
                        std::memcpy(bp + i * 4, &v, sizeof(v));
                    }
                    break;
                case weights::Storage::f16:
                    for (int i = 0; i < 32; ++i) {
                        write_u16(bp + i * 2, seppia::f32_to_f16(static_cast<float>(rng.normal())));
                    }
                    break;
                case weights::Storage::bf16:
                    for (int i = 0; i < 32; ++i) {
                        write_u16(bp + i * 2,
                                  seppia::f32_to_bf16(static_cast<float>(rng.normal())));
                    }
                    break;
                case weights::Storage::fp8_e4m3:
                    for (int i = 0; i < 32; ++i) {
                        uint8_t byte = static_cast<uint8_t>(rng.next() & 0xFFu);
                        if ((byte & 0x7Fu) == 0x7Fu) byte = 0x38u;
                        bp[i] = byte;
                    }
                    break;
                case weights::Storage::q4_0:
                case weights::Storage::iq4_nl:
                    write_u16(bp, seppia::f32_to_f16(d));
                    for (int i = 0; i < 16; ++i) bp[2 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q4_1:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u16(bp + 2, seppia::f32_to_f16(m));
                    for (int i = 0; i < 16; ++i) bp[4 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q5_0:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u32(bp + 2, static_cast<uint32_t>(rng.next()));
                    for (int i = 0; i < 16; ++i) bp[6 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q5_1:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u16(bp + 2, seppia::f32_to_f16(m));
                    write_u32(bp + 4, static_cast<uint32_t>(rng.next()));
                    for (int i = 0; i < 16; ++i) bp[8 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q8_0:
                    write_u16(bp, seppia::f32_to_f16(d));
                    for (int i = 0; i < 32; ++i) bp[2 + i] = static_cast<uint8_t>(rng.next());
                    break;
                default:
                    break;
            }
        }
    }
    return raw;
}

q4::PleParams make_test_ple_params(int head_dim) {
    q4::PleParams pp{};
    pp.layer_idx = 0;
    pp.ngram_size = 3;
    pp.heads_per_ngram = 4;
    pp.n_heads = 8;
    pp.embed_dim = pp.n_heads * head_dim;
    pp.head_dim = head_dim;
    pp.conv_k = 4;
    pp.eos_token_id = 2;
    pp.image_token_id = 3;
    pp.multipliers[0] = 0x9E3779B97F4A7C15ULL | 1ULL;
    pp.multipliers[1] = 0xBF58476D1CE4E5B9ULL | 1ULL;
    pp.multipliers[2] = 0x94D049BB133111EBULL | 1ULL;
    uint32_t offset = 0;
    const std::array<uint32_t, 8> primes = {17, 19, 23, 29, 31, 37, 41, 43};
    for (int h = 0; h < pp.n_heads; ++h) {
        pp.head_offsets[static_cast<std::size_t>(h)] = offset;
        pp.head_vocab_sizes[static_cast<std::size_t>(h)] = primes[static_cast<std::size_t>(h)];
        offset += primes[static_cast<std::size_t>(h)];
    }
    pp.total_rows = offset;
    return pp;
}

q4k::PleDeviceParams make_device_params(const q4::PleParams& pp, float fp8_scale = 0.75f) noexcept {
    q4k::PleDeviceParams dp{};
    for (int i = 0; i < q4::k_max_ple_ngram; ++i) {
        dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
    }
    for (int h = 0; h < q4::k_max_ple_heads; ++h) {
        dp.head_vocab_sizes[h] = pp.head_vocab_sizes[static_cast<std::size_t>(h)];
        dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
    }
    dp.total_rows = pp.total_rows;
    dp.ngram_size = pp.ngram_size;
    dp.heads_per_ngram = pp.heads_per_ngram;
    dp.n_heads = pp.n_heads;
    dp.head_dim = pp.head_dim;
    dp.eos_token_id = pp.eos_token_id;
    dp.fallback_token_id = pp.image_token_id;
    dp.fp8_scale = fp8_scale;
    return dp;
}

void test_ple_uva_storage_matrix(Stream stream) {
    VramScope vram_guard;
    constexpr std::array<weights::Storage, 10> k_storages = {
        weights::Storage::f32,      weights::Storage::f16,  weights::Storage::bf16,
        weights::Storage::fp8_e4m3, weights::Storage::q4_0, weights::Storage::q4_1,
        weights::Storage::q5_0,     weights::Storage::q5_1, weights::Storage::q8_0,
        weights::Storage::iq4_nl,
    };

    Rng rng(440);
    for (int head_dim : {128, 64}) {
        const q4::PleParams pp = make_test_ple_params(head_dim);
        const q4k::PleDeviceParams dp = make_device_params(pp, 0.75f);

        const std::vector<int32_t> tokens = {11, 27, 2, 42, -1, 99, 2, 42};
        const std::vector<int32_t> prev = {5, 8};
        std::vector<int32_t> cpu_rows(tokens.size() * static_cast<std::size_t>(pp.n_heads));
        q4::hash_tokens(pp, tokens, prev, cpu_rows);

        DeviceArray<int32_t> d_tokens(tokens);
        DeviceArray<int32_t> d_prev(prev);

        const std::vector<int32_t> batch_tokens = {11, 27, 42, 99, 77};
        const std::vector<int32_t> slot_prev = {
            5, 8, 0, 0,
            13, 17, 0, 0,
        };
        const std::array<kernels::SlotInput, 2> slot_inputs{{
            {.slot_id = 0, .seq_tokens = 2, .draft_tokens = 2, .offset_rows = 0},
            {.slot_id = 1, .seq_tokens = 2, .draft_tokens = 1, .offset_rows = 3},
        }};
        std::vector<int32_t> slot_cpu_rows(batch_tokens.size() *
                                           static_cast<std::size_t>(pp.n_heads));
        q4::hash_tokens(pp, std::span<const int32_t>(batch_tokens.data(), 3),
                        std::span<const int32_t>(slot_prev.data(), 2),
                        std::span<int32_t>(slot_cpu_rows.data(), 3u * pp.n_heads));
        q4::hash_tokens(pp, std::span<const int32_t>(batch_tokens.data() + 3, 2),
                        std::span<const int32_t>(slot_prev.data() + 4, 2),
                        std::span<int32_t>(slot_cpu_rows.data() + 3u * pp.n_heads, 2u * pp.n_heads));

        DeviceArray<int32_t> d_batch_tokens(batch_tokens);
        DeviceArray<int32_t> d_slot_prev(slot_prev);
        DeviceArray<kernels::SlotInput> d_slots{std::span<const kernels::SlotInput>(slot_inputs)};

        std::vector<uint64_t> cpu_rows_u64(cpu_rows.size());
        for (std::size_t i = 0; i < cpu_rows.size(); ++i) {
            cpu_rows_u64[i] = static_cast<uint64_t>(cpu_rows[i]);
        }
        std::vector<uint64_t> uniq_rows(cpu_rows.size(), 0u);
        std::vector<uint16_t> inv_rows(cpu_rows.size(), 0u);
        const std::size_t unique_count =
            weights::dedup_row_ids_u64(cpu_rows_u64, uniq_rows, inv_rows);
        SEPPIA_TEST_CHECK(unique_count > 0u && unique_count < cpu_rows.size());
        DeviceArray<uint16_t> d_inv(inv_rows);

        for (weights::Storage st : k_storages) {
            SEPPIA_TEST_CHECK(q4k::supports_ple_uva_storage(st));
            const std::size_t row_bytes = q4::storage_row_bytes(st, head_dim);
            SEPPIA_TEST_EQ(row_bytes,
                           *weights::storage_bytes(st, static_cast<std::size_t>(head_dim)));

            const std::vector<uint8_t> table =
                build_random_ple_table(st, static_cast<int>(pp.total_rows), head_dim, rng);
            DeviceArray<uint8_t> d_table(table);
            q4k::PleUvaView single_view{};
            single_view.slice_ptrs[0] = d_table.get();
            single_view.slice_count = 1;
            single_view.total_rows = pp.total_rows;

            const weights::UvaSlicePlan plan = weights::plan_uva_slices(
                static_cast<std::size_t>(pp.total_rows), row_bytes, row_bytes * 64u);
            SEPPIA_TEST_CHECK(plan.valid && plan.slice_count >= 4u);
            std::vector<cuda::PinnedHost> pinned_slices;
            pinned_slices.reserve(plan.slice_count);
            q4k::PleUvaView sliced_view{};
            sliced_view.slice_count = static_cast<uint32_t>(plan.slice_count);
            sliced_view.row_shift = plan.row_shift;
            sliced_view.row_mask = plan.row_mask;
            sliced_view.total_rows = static_cast<uint64_t>(plan.total_rows);
            std::size_t byte_off = 0;
            for (std::size_t s = 0; s < plan.slice_count; ++s) {
                const std::size_t sz = plan.slice_bytes[s];
                auto pin = cuda::try_pin(sz);
                SEPPIA_TEST_CHECK(pin.has_value() && pin->device_ptr() != nullptr);
                std::memcpy(pin->data(), table.data() + byte_off, sz);
                sliced_view.slice_ptrs[s] = pin->device_ptr();
                pinned_slices.push_back(std::move(*pin));
                byte_off += sz;
            }
            SEPPIA_TEST_EQ(byte_off, table.size());

            const int n_blocks = head_dim / 32;
            const std::size_t blk_bytes = row_bytes / static_cast<std::size_t>(n_blocks);
            const std::size_t solo_elems = tokens.size() * static_cast<std::size_t>(pp.embed_dim);

            DeviceArray<uint16_t> d_out_single(solo_elems);
            DeviceArray<uint16_t> d_out_sliced(solo_elems);
            DeviceArray<uint16_t> d_out_indexed(solo_elems);

            q4k::ple_uva_gather_dequant(st, single_view, dp, d_tokens.get(), d_prev.get(), nullptr,
                                        static_cast<int>(tokens.size()),
                                        reinterpret_cast<__nv_bfloat16*>(d_out_single.get()),
                                        static_cast<cudaStream_t>(stream));
            q4k::ple_uva_gather_dequant(st, sliced_view, dp, d_tokens.get(), d_prev.get(), nullptr,
                                        static_cast<int>(tokens.size()),
                                        reinterpret_cast<__nv_bfloat16*>(d_out_sliced.get()),
                                        static_cast<cudaStream_t>(stream));

            std::vector<uint8_t> raw_unique(unique_count * row_bytes, 0u);
            for (std::size_t u = 0; u < unique_count; ++u) {
                std::memcpy(raw_unique.data() + u * row_bytes,
                            table.data() + uniq_rows[u] * row_bytes, row_bytes);
            }
            DeviceArray<uint8_t> d_raw_unique(raw_unique);
            q4k::ple_gather_dequant_indexed(
                st, d_raw_unique.get(), d_inv.get(), static_cast<int>(cpu_rows.size()), head_dim,
                dp.fp8_scale, reinterpret_cast<__nv_bfloat16*>(d_out_indexed.get()),
                static_cast<cudaStream_t>(stream));
            cuda::sync_download(stream);

            const std::vector<uint16_t> got_single = d_out_single.download();
            const std::vector<uint16_t> got_sliced = d_out_sliced.download();
            const std::vector<uint16_t> got_indexed = d_out_indexed.download();
            SEPPIA_TEST_EQ(got_sliced, got_single);
            SEPPIA_TEST_EQ(got_indexed, got_single);

            for (std::size_t t = 0; t < tokens.size(); ++t) {
                for (int h = 0; h < pp.n_heads; ++h) {
                    const int32_t row = cpu_rows[t * static_cast<std::size_t>(pp.n_heads) + h];
                    const uint8_t* row_ptr =
                        table.data() + static_cast<std::size_t>(row) * row_bytes;
                    for (int blk = 0; blk < n_blocks; ++blk) {
                        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * blk_bytes;
                        for (int off = 0; off < 32; ++off) {
                            const uint16_t exp = ref_dequant_elem_bf16(st, bp, off, dp.fp8_scale);
                            const std::size_t idx =
                                (t * static_cast<std::size_t>(pp.n_heads) +
                                 static_cast<std::size_t>(h)) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(blk * 32 + off);
                            SEPPIA_TEST_EQ(got_single[idx], exp);
                        }
                    }
                }
            }

            const std::size_t slot_elems =
                batch_tokens.size() * static_cast<std::size_t>(pp.embed_dim);
            DeviceArray<uint16_t> d_slot_single(slot_elems);
            DeviceArray<uint16_t> d_slot_sliced(slot_elems);
            q4k::ple_uva_gather_dequant_slots(
                st, single_view, dp, d_batch_tokens.get(), d_slot_prev.get(), 4, d_slots.get(),
                static_cast<int>(slot_inputs.size()), static_cast<int>(batch_tokens.size()),
                reinterpret_cast<__nv_bfloat16*>(d_slot_single.get()),
                static_cast<cudaStream_t>(stream));
            q4k::ple_uva_gather_dequant_slots(
                st, sliced_view, dp, d_batch_tokens.get(), d_slot_prev.get(), 4, d_slots.get(),
                static_cast<int>(slot_inputs.size()), static_cast<int>(batch_tokens.size()),
                reinterpret_cast<__nv_bfloat16*>(d_slot_sliced.get()),
                static_cast<cudaStream_t>(stream));
            cuda::sync_download(stream);

            const std::vector<uint16_t> got_slots = d_slot_single.download();
            const std::vector<uint16_t> got_slots_sliced = d_slot_sliced.download();
            SEPPIA_TEST_EQ(got_slots_sliced, got_slots);

            for (std::size_t r = 0; r < batch_tokens.size(); ++r) {
                for (int h = 0; h < pp.n_heads; ++h) {
                    const int32_t row =
                        slot_cpu_rows[r * static_cast<std::size_t>(pp.n_heads) + h];
                    const uint8_t* row_ptr =
                        table.data() + static_cast<std::size_t>(row) * row_bytes;
                    for (int blk = 0; blk < n_blocks; ++blk) {
                        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * blk_bytes;
                        for (int off = 0; off < 32; ++off) {
                            const uint16_t exp = ref_dequant_elem_bf16(st, bp, off, dp.fp8_scale);
                            const std::size_t idx =
                                (r * static_cast<std::size_t>(pp.n_heads) +
                                 static_cast<std::size_t>(h)) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(blk * 32 + off);
                            SEPPIA_TEST_EQ(got_slots[idx], exp);
                        }
                    }
                }
            }
        }
    }
}

void test_host_table_uva_slices_and_direct_parity(Stream stream) {
    VramScope vram_guard;
    test::TempDir tmp("seppia_l0_ple_uva_direct");
    constexpr int k_head_dim = 128;
    const q4::PleParams pp = make_test_ple_params(k_head_dim);
    const q4k::PleDeviceParams dp = make_device_params(pp, 1.0f);
    Rng rng(901);

    const std::vector<uint8_t> raw_u8 =
        build_random_ple_table(weights::Storage::bf16, static_cast<int>(pp.total_rows),
                               k_head_dim, rng);
    std::vector<std::byte> payload(raw_u8.size());
    std::memcpy(payload.data(), raw_u8.data(), raw_u8.size());

    const std::filesystem::path st_path = tmp.child("ple_l0.safetensors");
    const std::vector<weights::safetensors::WriteTensor> st = {
        {"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight",
         weights::Storage::bf16, {static_cast<int64_t>(pp.total_rows), k_head_dim}, payload},
    };
    weights::safetensors::write_file(st_path, st);

    const weights::checkpoint::Bundle bundle(st_path);
    q4::PleTable uva_tbl;
    q4::PleTable mmap_tbl;
    q4::PleTable dir_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(uva_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(mmap_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(dir_tbl, pp, bundle, false));
    (void)dir_tbl.host.enable_direct_io(std::size_t{32} << 10);

    std::string uva_err;
    auto uva_slices = weights::HostTableUvaSlices::try_create(
        uva_tbl.host, uva_tbl.host.row_bytes() * 64u, 0, &uva_err);
    SEPPIA_TEST_CHECK(uva_slices.has_value() && uva_slices->active());
    SEPPIA_TEST_CHECK(uva_slices->slice_count() >= 4u);

    const std::array<int32_t, 8> tree_tokens = {11, 2, 2, 27, 42, 2, 99, 42};
    const std::array<int8_t, 8> tree_parents = {-1, 0, 0, 1, 2, 0, 3, 2};
    const std::array<int32_t, 2> prev = {5, 8};
    const std::size_t n_rows = tree_tokens.size() * static_cast<std::size_t>(pp.n_heads);
    std::vector<int32_t> row_ids(n_rows, 0);
    q4::hash_tokens(pp, tree_tokens, prev, row_ids, tree_parents);

    std::vector<uint64_t> in_u64(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) in_u64[i] = static_cast<uint64_t>(row_ids[i]);
    std::vector<uint64_t> uniq_u64(n_rows, 0u);
    std::vector<uint16_t> inv_u16(n_rows, 0u);
    const std::size_t unique_count = weights::dedup_row_ids_u64(in_u64, uniq_u64, inv_u16);
    SEPPIA_TEST_CHECK(unique_count < n_rows);

    std::vector<std::byte> mmap_raw(unique_count * uva_tbl.host.row_bytes());
    std::vector<std::byte> dir_raw(unique_count * uva_tbl.host.row_bytes());
    mmap_tbl.host.gather_rows_u64(std::span<const uint64_t>(uniq_u64.data(), unique_count),
                                  mmap_raw.data());
    dir_tbl.host.gather_rows_u64(std::span<const uint64_t>(uniq_u64.data(), unique_count),
                                 dir_raw.data());
    SEPPIA_TEST_EQ(std::memcmp(mmap_raw.data(), dir_raw.data(), mmap_raw.size()), 0);

    DeviceArray<int32_t> d_tok(std::vector<int32_t>(tree_tokens.begin(), tree_tokens.end()));
    DeviceArray<int32_t> d_prev(std::vector<int32_t>(prev.begin(), prev.end()));
    DeviceArray<int8_t> d_par(std::vector<int8_t>(tree_parents.begin(), tree_parents.end()));
    DeviceArray<uint16_t> d_inv(inv_u16);
    DeviceArray<std::byte> d_mmap_raw(mmap_raw);
    DeviceArray<std::byte> d_dir_raw(dir_raw);

    const std::size_t out_elems = tree_tokens.size() * static_cast<std::size_t>(pp.embed_dim);
    DeviceArray<uint16_t> d_out_uva(out_elems);
    DeviceArray<uint16_t> d_out_mmap(out_elems);
    DeviceArray<uint16_t> d_out_dir(out_elems);

    q4k::ple_uva_gather_dequant(weights::Storage::bf16, uva_slices->view(), dp, d_tok.get(),
                                d_prev.get(), d_par.get(), static_cast<int>(tree_tokens.size()),
                                reinterpret_cast<__nv_bfloat16*>(d_out_uva.get()),
                                static_cast<cudaStream_t>(stream));
    q4k::ple_gather_dequant_indexed(weights::Storage::bf16, d_mmap_raw.get(), d_inv.get(),
                                    static_cast<int>(n_rows), k_head_dim, dp.fp8_scale,
                                    reinterpret_cast<__nv_bfloat16*>(d_out_mmap.get()),
                                    static_cast<cudaStream_t>(stream));
    q4k::ple_gather_dequant_indexed(weights::Storage::bf16, d_dir_raw.get(), d_inv.get(),
                                    static_cast<int>(n_rows), k_head_dim, dp.fp8_scale,
                                    reinterpret_cast<__nv_bfloat16*>(d_out_dir.get()),
                                    static_cast<cudaStream_t>(stream));
    cuda::sync_download(stream);

    const std::vector<uint16_t> got_uva = d_out_uva.download();
    const std::vector<uint16_t> got_mmap = d_out_mmap.download();
    const std::vector<uint16_t> got_dir = d_out_dir.download();
    SEPPIA_TEST_EQ(got_mmap, got_uva);
    SEPPIA_TEST_EQ(got_dir, got_uva);
}

void test_upfront_uva_ring_policy_and_large_prefill(Stream stream) {
    VramScope vram_guard;
    SEPPIA_TEST_CHECK(!q4::needs_ple_staging_ring(true, true, 128));
    SEPPIA_TEST_CHECK(q4::needs_ple_staging_ring(true, true, 320));

    constexpr int k_head_dim = 128;
    constexpr int k_prefill_tokens = 320;
    const q4::PleParams pp = make_test_ple_params(k_head_dim);
    const q4k::PleDeviceParams dp = make_device_params(pp, 1.0f);
    Rng rng(1203);

    const std::size_t row_bytes = q4::storage_row_bytes(weights::Storage::q4_0, k_head_dim);
    const std::vector<uint8_t> table =
        build_random_ple_table(weights::Storage::q4_0, static_cast<int>(pp.total_rows),
                               k_head_dim, rng);
    DeviceArray<uint8_t> d_table(table);
    q4k::PleUvaView uva_view{};
    uva_view.slice_ptrs[0] = d_table.get();
    uva_view.slice_count = 1;
    uva_view.total_rows = pp.total_rows;

    std::vector<int32_t> prefill_tokens(static_cast<std::size_t>(k_prefill_tokens));
    for (int i = 0; i < k_prefill_tokens; ++i) {
        prefill_tokens[static_cast<std::size_t>(i)] = static_cast<int32_t>((i * 37 + 13) % 5000);
    }
    const std::vector<int32_t> prev = {1, 2};
    const std::size_t n_rows =
        static_cast<std::size_t>(k_prefill_tokens) * static_cast<std::size_t>(pp.n_heads);
    std::vector<int32_t> row_ids(n_rows, 0);
    q4::hash_tokens(pp, prefill_tokens, prev, row_ids);

    std::vector<uint8_t> staged_raw(n_rows * row_bytes);
    for (std::size_t r = 0; r < n_rows; ++r) {
        std::memcpy(staged_raw.data() + r * row_bytes,
                    table.data() + static_cast<std::size_t>(row_ids[r]) * row_bytes, row_bytes);
    }
    DeviceArray<int32_t> d_tokens(prefill_tokens);
    DeviceArray<int32_t> d_prev(prev);
    DeviceArray<uint8_t> d_staged_raw(staged_raw);

    const std::size_t out_elems =
        static_cast<std::size_t>(k_prefill_tokens) * static_cast<std::size_t>(pp.embed_dim);
    DeviceArray<uint16_t> d_out_uva(out_elems);
    DeviceArray<uint16_t> d_out_staged(out_elems);

    q4k::ple_uva_gather_dequant(weights::Storage::q4_0, uva_view, dp, d_tokens.get(), d_prev.get(),
                                nullptr, k_prefill_tokens,
                                reinterpret_cast<__nv_bfloat16*>(d_out_uva.get()),
                                static_cast<cudaStream_t>(stream));
    q4k::ple_gather_dequant_indexed(weights::Storage::q4_0, d_staged_raw.get(), nullptr,
                                    static_cast<int>(n_rows), k_head_dim, dp.fp8_scale,
                                    reinterpret_cast<__nv_bfloat16*>(d_out_staged.get()),
                                    static_cast<cudaStream_t>(stream));
    cuda::sync_download(stream);

    SEPPIA_TEST_EQ(d_out_staged.download(), d_out_uva.download());
}

void test_ple_ping_pong_events_and_cancel_drain(Stream compute_stream) {
    VramScope vram_guard;
    constexpr int k_head_dim = 128;
    constexpr int k_tree_m = 8;
    const q4::PleParams pp = make_test_ple_params(k_head_dim);
    const std::size_t row_bytes = q4::storage_row_bytes(weights::Storage::bf16, k_head_dim);
    const std::size_t n_rows = static_cast<std::size_t>(k_tree_m * pp.n_heads);
    Rng rng(1777);
    const std::vector<uint8_t> table =
        build_random_ple_table(weights::Storage::bf16, static_cast<int>(pp.total_rows),
                               k_head_dim, rng);

    cuda::OwnedStream copy_stream = cuda::OwnedStream::create(false);
    std::array<cuda::Event, 2> ready_ev{cuda::Event::create(), cuda::Event::create()};
    std::array<cuda::Event, 2> consumed_ev{cuda::Event::create(), cuda::Event::create()};
    std::array<cuda::Event, 2> host_done_ev{cuda::Event::create(), cuda::Event::create()};
    std::array<cuda::Event, 2> spec_ready_ev{cuda::Event::create(), cuda::Event::create()};
    std::array<cuda::Event, 2> spec_d2h_ev{cuda::Event::create(), cuda::Event::create()};

    std::array<cuda::PinnedHost, 2> host_ring;
    std::array<cuda::DeviceBuffer, 2> dev_raw;
    std::array<cuda::PinnedHost, 2> inv_host;
    std::array<cuda::DeviceBuffer, 2> inv_dev;
    std::array<cuda::PinnedHost, 2> spec_host;
    for (int s = 0; s < 2; ++s) {
        const auto su = static_cast<std::size_t>(s);
        auto p_raw = cuda::try_pin(n_rows * row_bytes);
        auto p_inv = cuda::try_pin(n_rows * sizeof(uint16_t));
        auto p_spec = cuda::try_pin(sizeof(kernels::TreeSpec));
        SEPPIA_TEST_CHECK(p_raw && p_inv && p_spec);
        host_ring[su] = std::move(*p_raw);
        inv_host[su] = std::move(*p_inv);
        spec_host[su] = std::move(*p_spec);
        dev_raw[su] = cuda::DeviceBuffer(n_rows * row_bytes);
        inv_dev[su] = cuda::DeviceBuffer(n_rows * sizeof(uint16_t));
    }

    auto src_spec_pin = cuda::try_pin(sizeof(kernels::TreeSpec));
    SEPPIA_TEST_CHECK(src_spec_pin.has_value());
    auto* src_spec_host = reinterpret_cast<kernels::TreeSpec*>(src_spec_pin->data());

    DeviceArray<kernels::TreeSpec> d_tree_spec(1);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_tree_m * pp.embed_dim));
    q4::PleStagingRing ring;

    for (int round = 0; round < 12; ++round) {
        *src_spec_host = kernels::make_linear_tree_spec(k_tree_m);
        for (int i = 0; i < k_tree_m; ++i) src_spec_host->tokens[i] = 10 + round * 3 + (i % 3);
        CUDA_CHECK(cudaMemcpyAsync(d_tree_spec.get(), src_spec_host, sizeof(kernels::TreeSpec),
                                   cudaMemcpyHostToDevice, compute_stream));

        const int slot = ring.next_slot();
        const auto idx = static_cast<std::size_t>(slot);
        spec_ready_ev[idx].record(compute_stream);
        spec_ready_ev[idx].wait(copy_stream.get());
        CUDA_CHECK(cudaMemcpyAsync(spec_host[idx].data(), d_tree_spec.get(),
                                   sizeof(kernels::TreeSpec), cudaMemcpyDeviceToHost,
                                   copy_stream.get()));
        spec_d2h_ev[idx].record(copy_stream.get());
        ring.set_tree_spec_d2h_pending(slot, true);

        if (!spec_d2h_ev[idx].is_ready()) cuda::sync_stage(spec_d2h_ev[idx]);
        ring.set_tree_spec_d2h_pending(slot, false);

        if (ring.is_host_in_flight(slot)) {
            if (!host_done_ev[idx].is_ready()) cuda::sync_stage(host_done_ev[idx]);
            ring.set_host_in_flight(slot, false);
        }

        const auto* h_ts = reinterpret_cast<const kernels::TreeSpec*>(spec_host[idx].data());
        std::vector<int32_t> row_ids(n_rows, 0);
        q4::hash_tokens(pp, std::span<const int32_t>(h_ts->tokens, k_tree_m), {}, row_ids,
                        std::span<const int8_t>(h_ts->parent, k_tree_m));
        std::vector<uint64_t> in_u64(n_rows);
        for (std::size_t i = 0; i < n_rows; ++i) in_u64[i] = static_cast<uint64_t>(row_ids[i]);
        std::vector<uint64_t> uniq_u64(n_rows, 0u);
        auto* inv_ptr = reinterpret_cast<uint16_t*>(inv_host[idx].data());
        const std::size_t unique_count = weights::dedup_row_ids_u64(
            in_u64, uniq_u64, std::span<uint16_t>(inv_ptr, n_rows));
        for (std::size_t u = 0; u < unique_count; ++u) {
            std::memcpy(host_ring[idx].data() + u * row_bytes,
                        table.data() + uniq_u64[u] * row_bytes, row_bytes);
        }
        if (ring.is_dev_in_use(slot)) {
            consumed_ev[idx].wait(copy_stream.get());
            ring.set_dev_in_use(slot, false);
        }
        dev_raw[idx].copy_from_host_async(host_ring[idx].data(), unique_count * row_bytes,
                                          copy_stream.get());
        inv_dev[idx].copy_from_host_async(inv_ptr, n_rows * sizeof(uint16_t), copy_stream.get());
        ready_ev[idx].record(copy_stream.get());
        host_done_ev[idx].record(copy_stream.get());
        ring.set_host_in_flight(slot, true);
        ring.activate_slot(slot, k_tree_m, static_cast<int>(unique_count), true);

        ready_ev[idx].wait(compute_stream);
        q4k::ple_gather_dequant_indexed(weights::Storage::bf16, dev_raw[idx].data(),
                                        reinterpret_cast<const uint16_t*>(inv_dev[idx].data()),
                                        static_cast<int>(n_rows), k_head_dim, 1.0f,
                                        reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                        static_cast<cudaStream_t>(compute_stream));
        consumed_ev[idx].record(compute_stream);
        ring.set_dev_in_use(slot, true);
    }

    ring.drain_all([&](int s, const q4::PleStagingSlotState& st) {
        const auto idx = static_cast<std::size_t>(s);
        if (st.tree_spec_d2h_pending) cuda::drain_teardown(spec_d2h_ev[idx]);
        if (st.host_in_flight) cuda::drain_teardown(host_done_ev[idx]);
        if (st.dev_in_use) cuda::drain_teardown(consumed_ev[idx]);
    });
    cuda::sync_download(compute_stream);
    cuda::sync_download(copy_stream.get());
}

void test_try_pin_sliced_atomic_partial_rollback() {
    VramScope vram_guard;
    {
        auto prime = cuda::try_pin(4096u);
        SEPPIA_TEST_CHECK(prime.has_value());
    }
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    constexpr std::size_t k_slice_bytes = std::size_t{256} << 10;

    const auto pin_lim =
        cuda::memory_ledger().probe(mem::Resource{mem::ResourceKind::pin});
    SEPPIA_TEST_CHECK(pin_lim.has_value());
    const std::size_t base_owned =
        std::max(pin_lim->account.owned_bytes, pin_lim->account.observed_used_bytes);

    {
        mem::CeilingScope tight_pin(
            cuda::memory_ledger(),
            {mem::Ceiling{mem::Resource{mem::ResourceKind::pin}, 0u,
                                        base_owned + 2u * k_slice_bytes}});
        std::string err;
        auto failed = cuda::try_pin_sliced(3u * k_slice_bytes, k_slice_bytes, 0u, &err);
        SEPPIA_TEST_CHECK(!failed.has_value());
        SEPPIA_TEST_CHECK(!err.empty());
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    }

    cuda::memory_ledger().verify();

    {
        std::string err;
        auto ok = cuda::try_pin_sliced(3u * k_slice_bytes, k_slice_bytes, 0u, &err);
        SEPPIA_TEST_CHECK(ok.has_value());
        SEPPIA_TEST_EQ(ok->slice_count(), std::size_t{3});
        SEPPIA_TEST_EQ(ok->total_bytes(), 3u * k_slice_bytes);
        for (std::size_t s = 0; s < ok->slice_count(); ++s) {
            SEPPIA_TEST_CHECK(ok->slice_data(s) != nullptr);
            SEPPIA_TEST_CHECK(ok->slice_device_ptr(s) != nullptr);
            SEPPIA_TEST_EQ(ok->slice(s).bytes(), k_slice_bytes);
        }
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

void test_ple_prev_ring_wrap_safety(Stream stream) {
    VramScope vram_guard;
    constexpr int k_iters = q4::k_ple_prev_ring_slots * 4;
    constexpr std::size_t k_ring_elems =
        static_cast<std::size_t>(q4::k_ple_prev_ring_slots) * q4::k_max_ple_ngram;
    constexpr std::size_t k_ring_bytes = k_ring_elems * sizeof(int32_t);
    constexpr std::size_t k_stall_bytes = std::size_t{4} << 20;

    auto host_pin = cuda::try_pin(k_ring_bytes);
    SEPPIA_TEST_CHECK(host_pin.has_value());
    cuda::DeviceBuffer dst_dev(static_cast<std::size_t>(q4::k_max_ple_ngram) * sizeof(int32_t));
    cuda::DeviceBuffer log_dev(static_cast<std::size_t>(k_iters) * q4::k_max_ple_ngram *
                               sizeof(int32_t));
    cuda::DeviceBuffer stall_src(k_stall_bytes);
    cuda::DeviceBuffer stall_dst(k_stall_bytes);
    CUDA_CHECK(cudaMemsetAsync(stall_src.data(), 0x5A, k_stall_bytes, stream));

    q4::PlePrevRing ring;
    ring.bind(reinterpret_cast<int32_t*>(host_pin->data()));

    for (int iter = 0; iter < k_iters; ++iter) {
        if ((iter & 7) == 0) {
            CUDA_CHECK(cudaMemcpyAsync(stall_dst.data(), stall_src.data(), k_stall_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        std::array<int32_t, q4::k_max_ple_ngram> vals{};
        for (int j = 0; j < q4::k_max_ple_ngram; ++j) {
            vals[static_cast<std::size_t>(j)] = iter * 100 + j + 1;
        }
        ring.upload(reinterpret_cast<int32_t*>(dst_dev.data()), vals, stream);
        auto* log_row = reinterpret_cast<int32_t*>(log_dev.data()) +
                        static_cast<std::size_t>(iter) * q4::k_max_ple_ngram;
        CUDA_CHECK(cudaMemcpyAsync(log_row, dst_dev.data(),
                                   static_cast<std::size_t>(q4::k_max_ple_ngram) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    ring.drain();
    for (bool f : ring.in_flight) SEPPIA_TEST_CHECK(!f);

    std::vector<int32_t> got(static_cast<std::size_t>(k_iters) * q4::k_max_ple_ngram, 0);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), log_dev.data(), got.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    for (int iter = 0; iter < k_iters; ++iter) {
        for (int j = 0; j < q4::k_max_ple_ngram; ++j) {
            const int32_t want = iter * 100 + j + 1;
            const int32_t actual =
                got[static_cast<std::size_t>(iter) * q4::k_max_ple_ngram +
                    static_cast<std::size_t>(j)];
            SEPPIA_TEST_EQ(actual, want);
        }
    }

    auto host_pin2 = cuda::try_pin(k_ring_bytes);
    SEPPIA_TEST_CHECK(host_pin2.has_value());
    ring.bind(reinterpret_cast<int32_t*>(host_pin2->data()));
    const std::array<int32_t, q4::k_max_ple_ngram> tail_vals{777, 778, 779, 780};
    ring.upload(reinterpret_cast<int32_t*>(dst_dev.data()), tail_vals, stream);
    ring.teardown();
    std::array<int32_t, q4::k_max_ple_ngram> tail_got{};
    CUDA_CHECK(cudaMemcpyAsync(tail_got.data(), dst_dev.data(),
                               tail_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    for (std::size_t j = 0; j < tail_vals.size(); ++j) {
        SEPPIA_TEST_EQ(tail_got[j], tail_vals[j]);
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_ple", [] {
        GpuContext gpu;
        test_ple_uva_storage_matrix(gpu.stream.get());
        test_host_table_uva_slices_and_direct_parity(gpu.stream.get());
        test_upfront_uva_ring_policy_and_large_prefill(gpu.stream.get());
        test_ple_ping_pong_events_and_cancel_drain(gpu.stream.get());
        test_try_pin_sliced_atomic_partial_rollback();
        test_ple_prev_ring_wrap_safety(gpu.stream.get());
    });
}
