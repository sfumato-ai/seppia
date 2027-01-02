#include "weights/io/checkpoint.h"
#include "core/os.h"
#include "core/perf.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "mem/plan.h"
#include "weights/host_table.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/probe.h"
#include "seppia/mem.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

void test_ple_storage_row_bytes_matrix() {
    constexpr std::array<weights::Storage, 10> k_storages = {
        weights::Storage::f32,      weights::Storage::f16,  weights::Storage::bf16,
        weights::Storage::fp8_e4m3, weights::Storage::q4_0, weights::Storage::q4_1,
        weights::Storage::q5_0,     weights::Storage::q5_1, weights::Storage::q8_0,
        weights::Storage::iq4_nl,
    };
    for (int cols : {32, 64, 128}) {
        for (weights::Storage st : k_storages) {
            const auto expected = weights::storage_bytes(st, static_cast<std::size_t>(cols));
            SEPPIA_TEST_CHECK(expected.has_value());
            SEPPIA_TEST_EQ(q4::storage_row_bytes(st, cols), *expected);
        }
    }
    SEPPIA_TEST_THROWS((void)q4::storage_row_bytes(weights::Storage::q5_1, 31), std::runtime_error);
}

void test_ple_host_table_loads_q5_1_gguf() {
    test::TempDir tmp("seppia_qwen4_ple_q5_1");
    const std::filesystem::path gguf_path = tmp.child("ple_q5_1.gguf");
    constexpr uint32_t k_ggml_q5_1 = 7u;
    constexpr int k_head_dim = 128;
    constexpr int k_rows = 8;
    const std::size_t row_bytes = *weights::storage_bytes(weights::Storage::q5_1, k_head_dim);
    std::vector<std::byte> payload(row_bytes * static_cast<std::size_t>(k_rows), std::byte{0x5A});

    test::GgufWriter w;
    w.header(1, 0);
    const std::array<uint64_t, 2> dims = {static_cast<uint64_t>(k_head_dim),
                                          static_cast<uint64_t>(k_rows)};
    w.add_tensor("per_layer_token_embd.weight", dims, k_ggml_q5_1, payload);
    w.emit_tensors(32);
    w.write_to(gguf_path);

    const weights::checkpoint::Bundle bundle(gguf_path);
    q4::PleParams pp{};
    pp.layer_idx = 0;
    pp.ngram_size = 3;
    pp.heads_per_ngram = 4;
    pp.n_heads = 8;
    pp.embed_dim = 8 * k_head_dim;
    pp.head_dim = k_head_dim;
    pp.conv_k = 4;
    pp.total_rows = k_rows;

    q4::PleTable tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, pp, bundle, false));
    SEPPIA_TEST_EQ(tbl.storage, weights::Storage::q5_1);
    SEPPIA_TEST_EQ(tbl.host.row_bytes(), row_bytes);
    SEPPIA_TEST_EQ(tbl.host.total_rows(), static_cast<std::size_t>(k_rows));
}

void test_ple_hash_tree_parents_eos_image_and_corrupt_guards() {
    ModelConfig cfg{};
    cfg.vocab_size = 248320;
    cfg.hidden = 2048;
    cfg.num_layers = 40;
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    SEPPIA_TEST_CHECK(pp.total_rows > 0);

    const std::vector<int32_t> tokens = {10, 20, 30, 40, 50, 60};
    const std::vector<int32_t> prev = {1, 2};
    std::vector<int32_t> out_lin(tokens.size() * static_cast<std::size_t>(pp.n_heads), -1);
    std::vector<int32_t> out_tree(tokens.size() * static_cast<std::size_t>(pp.n_heads), -1);
    const std::vector<int8_t> lin_parents = {-1, 0, 1, 2, 3, 4};

    q4::hash_tokens(pp, tokens, prev, out_lin);
    q4::hash_tokens(pp, tokens, prev, out_tree, lin_parents);
    SEPPIA_TEST_EQ(out_lin, out_tree);
    for (int32_t r : out_lin) {
        SEPPIA_TEST_CHECK(r >= 0 && static_cast<uint64_t>(r) < pp.total_rows);
    }

    const std::vector<int8_t> branch_parents = {-1, 0, 0, 1, 2, 2};
    std::vector<int32_t> out_branch(tokens.size() * static_cast<std::size_t>(pp.n_heads), -1);
    q4::hash_tokens(pp, tokens, prev, out_branch, branch_parents);
    const auto h_sz = static_cast<std::size_t>(pp.n_heads);
    const std::array<int32_t, 2> seq_0_2 = {tokens[0], tokens[2]};
    std::vector<int32_t> tmp_0_2(2u * h_sz, -1);
    q4::hash_tokens(pp, seq_0_2, prev, tmp_0_2);
    for (std::size_t h = 0; h < h_sz; ++h) {
        SEPPIA_TEST_EQ(out_branch[2u * h_sz + h], tmp_0_2[h_sz + h]);
    }

    const std::vector<int32_t> with_eos = {10, pp.eos_token_id, 30, pp.image_token_id, 50};
    const std::vector<int32_t> with_neg = {10, -5, 30, -9, 50};
    std::vector<int32_t> out_eos(with_eos.size() * h_sz, -1);
    std::vector<int32_t> out_neg(with_neg.size() * h_sz, -1);
    q4::hash_tokens(pp, with_eos, {}, out_eos);
    q4::hash_tokens(pp, with_neg, {}, out_neg);
    for (std::size_t h = 0; h < h_sz; ++h) {
        SEPPIA_TEST_EQ(out_eos[2u * h_sz + h], out_neg[2u * h_sz + h]);
        SEPPIA_TEST_EQ(out_eos[4u * h_sz + h], out_neg[4u * h_sz + h]);
    }

    {
        q4::PleParams bad_zero = pp;
        bad_zero.head_vocab_sizes[0] = 0;
        std::vector<int32_t> out_z(h_sz, -1);
        q4::hash_tokens(bad_zero, std::span<const int32_t>(tokens.data(), 1), {}, out_z);
        for (int32_t r : out_z) {
            SEPPIA_TEST_CHECK(r >= 0 && static_cast<uint64_t>(r) < bad_zero.total_rows);
        }
    }
    {
        q4::PleParams bad_oob = pp;
        bad_oob.head_offsets[0] = static_cast<uint32_t>(bad_oob.total_rows);
        std::vector<int32_t> out_oob(h_sz, -1);
        q4::hash_tokens(bad_oob, std::span<const int32_t>(tokens.data(), 1), {}, out_oob);
        for (int32_t r : out_oob) {
            SEPPIA_TEST_CHECK(r >= 0 && static_cast<uint64_t>(r) < bad_oob.total_rows);
        }
    }
    {
        q4::PleParams zero_rows = pp;
        zero_rows.total_rows = 0;
        std::vector<int32_t> out_zr(h_sz, -1);
        q4::hash_tokens(zero_rows, std::span<const int32_t>(tokens.data(), 1), {}, out_zr);
        for (int32_t r : out_zr) SEPPIA_TEST_EQ(r, 0);
    }
}

void test_ple_from_bundle_and_load_reject_corrupt_metadata() {
    test::TempDir tmp("seppia_qwen4_ple_corrupt");
    ModelConfig cfg{};
    cfg.vocab_size = 1024;
    cfg.hidden = 256;
    cfg.num_layers = 4;
    cfg.ple_layer_idx = 0;
    cfg.ple_ngram_size = 3;
    cfg.ple_heads_per_ngram = 2;
    cfg.ple_embed_dim = 4 * 32;

    constexpr int k_head_dim = 32;
    constexpr int k_rows = 16;
    const std::size_t row_bytes = static_cast<std::size_t>(k_head_dim) * sizeof(uint16_t);
    std::vector<std::byte> payload(row_bytes * static_cast<std::size_t>(k_rows), std::byte{0});

    auto write_bundle = [&](const std::string& subdir, const std::vector<int64_t>& offs,
                            const std::vector<int64_t>& vocs) {
        const std::filesystem::path dir = tmp.child(subdir);
        std::filesystem::create_directories(dir);
        const std::filesystem::path st_path = dir / "model.safetensors";
        const std::vector<int64_t> mults = {3, 5, 7};
        auto as_bytes = [](const std::vector<int64_t>& v) {
            std::vector<std::byte> b(v.size() * sizeof(int64_t));
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        const std::vector<std::byte> mults_b = as_bytes(mults);
        const std::vector<std::byte> offs_b = as_bytes(offs);
        const std::vector<std::byte> vocs_b = as_bytes(vocs);
        const std::string base = "model.layers.0.ple.ple_embedding.";
        const std::vector<weights::safetensors::WriteTensor> st = {
            {base + "layer_multipliers", weights::Storage::i64, {3}, mults_b},
            {base + "ngram_heads_offsets", weights::Storage::i64, {static_cast<int64_t>(offs.size())},
             offs_b},
            {base + "ngram_heads_vocab_sizes", weights::Storage::i64,
             {static_cast<int64_t>(vocs.size())}, vocs_b},
            {base + "ngram_embedding.weight", weights::Storage::bf16, {k_rows, k_head_dim}, payload},
        };
        weights::safetensors::write_file(st_path, st);
        return st_path;
    };

    {
        const auto p = write_bundle("zero_vocab", {0, 4, 8, 12}, {0, 4, 4, 4});
        const weights::checkpoint::Bundle bundle(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, bundle), std::runtime_error);
    }
    {
        const auto p = write_bundle("u64_overflow", {0, 4, 8, 12}, {int64_t{1} << 33, 4, 4, 4});
        const weights::checkpoint::Bundle bundle(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, bundle), std::runtime_error);
    }
    {
        const auto p = write_bundle("oob_table", {0, 4, 8, 14}, {4, 4, 4, 4});
        const weights::checkpoint::Bundle bundle(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, bundle), std::runtime_error);
    }
    {
        const auto p = write_bundle("valid", {0, 4, 8, 12}, {4, 4, 4, 4});
        const weights::checkpoint::Bundle bundle(p);
        q4::PleParams ok = q4::PleParams::from_bundle(cfg, bundle);
        SEPPIA_TEST_EQ(ok.total_rows, uint64_t{16});
        q4::PleTable tbl;
        SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, ok, bundle, false));

        q4::PleParams bad_host = ok;
        bad_host.head_offsets[3] = 15;
        SEPPIA_TEST_THROWS((void)q4::load_ple_table(tbl, bad_host, bundle, false),
                           std::runtime_error);

        const std::filesystem::path trunc_st = tmp.child("truncated_ple.safetensors");
        const std::vector<std::byte> trunc_payload(row_bytes * 12u, std::byte{0});
        const weights::safetensors::WriteTensor wt{
            "model.layers.0.ple.ple_embedding.ngram_embedding.weight", weights::Storage::bf16,
            {12, k_head_dim}, trunc_payload};
        weights::safetensors::write_file(trunc_st, std::span(&wt, 1));
        const weights::checkpoint::Bundle trunc_bundle(trunc_st);
        q4::PleTable trunc_tbl;
        SEPPIA_TEST_THROWS((void)q4::load_ple_table(trunc_tbl, ok, trunc_bundle, false),
                           std::runtime_error);
    }

    {
        auto write_fp8_ple_gguf = [&](const std::string& fname, float scale_val) {
            const std::filesystem::path gp = tmp.child(fname);
            constexpr uint32_t k_ggml_f8_e4m3 = 43u;
            constexpr uint32_t k_ggml_f32 = 0u;
            const std::vector<std::byte> fp8_data(static_cast<std::size_t>(k_rows * k_head_dim),
                                                  std::byte{0x38});
            std::vector<std::byte> sc_bytes(sizeof(float));
            std::memcpy(sc_bytes.data(), &scale_val, sizeof(float));
            test::GgufWriter w;
            w.header(2, 0);
            const std::array<uint64_t, 2> d_w = {static_cast<uint64_t>(k_head_dim),
                                                 static_cast<uint64_t>(k_rows)};
            const std::array<uint64_t, 1> d_s = {1u};
            w.add_tensor("per_layer_token_embd.weight", d_w, k_ggml_f8_e4m3, fp8_data);
            w.add_tensor("per_layer_token_embd.scale", d_s, k_ggml_f32, sc_bytes);
            w.emit_tensors(32);
            w.write_to(gp);
            return gp;
        };

        q4::PleParams pp{};
        pp.layer_idx = 0;
        pp.ngram_size = 3;
        pp.heads_per_ngram = 1;
        pp.n_heads = 2;
        pp.embed_dim = 2 * k_head_dim;
        pp.head_dim = k_head_dim;
        pp.conv_k = 4;
        pp.total_rows = k_rows;
        pp.head_offsets[0] = 0;
        pp.head_vocab_sizes[0] = 8;
        pp.head_offsets[1] = 8;
        pp.head_vocab_sizes[1] = 8;

        for (const auto& [fname, bad_scale] : {
                 std::pair{"ple_scale_nan.gguf", std::numeric_limits<float>::quiet_NaN()},
                 std::pair{"ple_scale_inf.gguf", std::numeric_limits<float>::infinity()},
                 std::pair{"ple_scale_zero.gguf", 0.0f},
                 std::pair{"ple_scale_neg.gguf", -0.5f},
             }) {
            const auto gp = write_fp8_ple_gguf(fname, bad_scale);
            const weights::checkpoint::Bundle b(gp);
            q4::PleTable t;
            SEPPIA_TEST_THROWS((void)q4::load_ple_table(t, pp, b, false), std::runtime_error);
        }

        const auto ok_gp = write_fp8_ple_gguf("ple_scale_ok.gguf", 0.25f);
        const weights::checkpoint::Bundle ok_b(ok_gp);
        q4::PleTable ok_t;
        SEPPIA_TEST_CHECK(q4::load_ple_table(ok_t, pp, ok_b, false));
        SEPPIA_TEST_EQ(ok_t.fp8_scale, 0.25f);
    }
}

void test_ple_io_modes_cache_clamp_and_prefetch_tsan() {
    test::TempDir tmp("seppia_qwen4_ple_io");
    constexpr int k_head_dim = 128;
    constexpr int k_rows = 256;
    const std::size_t row_bytes = static_cast<std::size_t>(k_head_dim) * sizeof(uint16_t);
    std::vector<std::byte> payload(row_bytes * static_cast<std::size_t>(k_rows));
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::byte>((i * 37u + 11u) & 0xFFu);
    }

    const std::filesystem::path st_path = tmp.child("ple_bf16.safetensors");
    const std::vector<weights::safetensors::WriteTensor> st = {
        {"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight",
         weights::Storage::bf16, {k_rows, k_head_dim}, payload},
    };
    weights::safetensors::write_file(st_path, st);

    q4::PleParams pp{};
    pp.layer_idx = 0;
    pp.ngram_size = 3;
    pp.heads_per_ngram = 4;
    pp.n_heads = 8;
    pp.embed_dim = 8 * k_head_dim;
    pp.head_dim = k_head_dim;
    pp.conv_k = 4;
    pp.total_rows = k_rows;

    const std::size_t clamped =
        q4::pick_ple_cache_bytes(payload.size(), payload.size() * 8u);
    SEPPIA_TEST_CHECK(clamped <= payload.size());
    SEPPIA_TEST_EQ(q4::pick_ple_cache_bytes(payload.size(), std::size_t{0}), std::size_t{0});

    const weights::checkpoint::Bundle bundle(st_path);
    q4::PleTable mmap_tbl;
    q4::PleTable dir_tbl;
    q4::PleTable ram_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(mmap_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(dir_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(ram_tbl, pp, bundle, false));

    std::vector<std::byte> ram_copy(ram_tbl.host.total_bytes());
    ram_tbl.host.copy_all_shards_to(ram_copy.data());
    ram_tbl.host.adopt_external_contiguous(ram_copy.data());
    (void)dir_tbl.host.enable_direct_io(std::size_t{64} << 10, "ple_direct_io_fallback");

    const std::vector<int32_t> probe = {0, 1, 7, 63, 128, 255, 7, 0};
    std::vector<std::byte> got_mmap(probe.size() * row_bytes);
    std::vector<std::byte> got_dir(probe.size() * row_bytes);
    std::vector<std::byte> got_ram(probe.size() * row_bytes);
    mmap_tbl.host.gather_rows_raw(probe, got_mmap.data());
    dir_tbl.host.gather_rows_raw(probe, got_dir.data());
    ram_tbl.host.gather_rows_raw(probe, got_ram.data());
    SEPPIA_TEST_EQ(std::memcmp(got_mmap.data(), got_ram.data(), got_ram.size()), 0);
    SEPPIA_TEST_EQ(std::memcmp(got_dir.data(), got_ram.data(), got_ram.size()), 0);

    for (const int n : {1, 511, 512, 513, 1023, 1024, 4099}) {
        std::vector<int32_t> ids(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = (i * 97 + 5) % k_rows;
        std::vector<std::byte> want(ids.size() * row_bytes);
        std::vector<std::byte> got(ids.size() * row_bytes);
        ram_tbl.host.gather_rows_raw(ids, want.data());
        mmap_tbl.host.gather_rows_raw(ids, got.data());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), want.data(), want.size()), 0);
    }
    const std::vector<int32_t> out_of_range = {0, k_rows};
    SEPPIA_TEST_THROWS(mmap_tbl.host.gather_rows_raw(out_of_range, got_mmap.data()),
                       std::exception);

    weights::HostTablePrefetchWorker worker;
    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                std::vector<int32_t> ids(16);
                std::vector<std::byte> dst(ids.size() * row_bytes);
                std::vector<std::byte> ref(ids.size() * row_bytes);
                gate.arrive_and_wait();
                for (int iter = 0; iter < 24; ++iter) {
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        ids[i] = static_cast<int32_t>((t * 17 + iter * 7 + static_cast<int>(i) * 5) %
                                                      k_rows);
                    }
                    ram_tbl.host.gather_rows_raw(ids, ref.data());
                    if (t < 2) {
                        weights::HostTablePrefetchJob job{};
                        job.slot = t;
                        job.table = &dir_tbl.host;
                        job.row_ids = ids;
                        job.host_dst = dst.data();
                        worker.submit(std::move(job));
                        worker.wait_slot(t);
                    } else {
                        dir_tbl.host.gather_rows_raw(ids, dst.data());
                    }
                    if (std::memcmp(dst.data(), ref.data(), dst.size()) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    worker.cancel_pending();
    worker.close();
    SEPPIA_TEST_EQ(failures.load(), 0);
}

void test_host_table_cache_ssot_pure_mem_and_planner_parity() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;

    const HostMemInfo mem128{128 * k_gib, 100 * k_gib, 100 * k_gib, 0};
    SEPPIA_TEST_EQ(mem::host_table_ram_headroom_bytes(mem128), 4 * k_gib);
    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(32 * k_gib, std::nullopt, mem128),
                   24 * k_gib);
    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(10 * k_gib, std::nullopt, mem128),
                   10 * k_gib);

    const HostMemInfo mem_tight{16 * k_gib, 2 * k_gib + 200 * k_mib, 2 * k_gib + 200 * k_mib, 0};
    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(10 * k_gib, std::nullopt, mem_tight),
                   std::size_t{0});

    perf::state().reset();
    const std::size_t clamped = weights::plan_host_table_cache_bytes(
        10 * k_gib, 8 * k_gib, mem_tight, "test_ple_cache_clamp", "ple");
    SEPPIA_TEST_EQ(clamped, 200 * k_mib);
    SEPPIA_TEST_EQ(test::perf_note_count("test_ple_cache_clamp"), std::size_t{1});

    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(10 * k_gib, std::size_t{0}, mem128),
                   std::size_t{0});
    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(0, std::nullopt, mem128), std::size_t{0});
    SEPPIA_TEST_EQ(weights::plan_host_table_cache_bytes(10 * k_gib, std::nullopt, HostMemInfo{}),
                   std::size_t{0});

    mem::DeviceSnapshot dev{};
    dev.device_id = 0;
    dev.facts.cc_major = 8;
    dev.facts.cc_minor = 9;
    dev.facts.sms = 128;
    dev.facts.vram_bytes = 24 * k_gib;
    dev.facts.has_fp8 = true;
    dev.total_vram_bytes = 24 * k_gib;
    dev.cuda_free_bytes = 22 * k_gib;
    dev.nvml_free_bytes = 22 * k_gib;
    dev.has_nvml_free = true;
    const std::array<mem::DeviceSnapshot, 1> devs{dev};

    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 512 * k_mib;
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill = mem::WorkingSet{256 * k_mib};
    fp.aux_mmap_bytes = 32 * k_gib;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_by_format[i] = {16, 64 * std::size_t{1024}, 4 * k_mib};
    }

    for (std::size_t total_gib : {16u, 64u, 128u, 512u}) {
        mem::HostSnapshot host{};
        host.mem.total_bytes = total_gib * k_gib;
        host.mem.available_bytes = (total_gib - 4) * k_gib;
        host.mem.commit_available_bytes = (total_gib - 4) * k_gib;
        host.pin_limit_bytes = (total_gib / 2) * k_gib;
        host.pin_headroom_bytes = 1 * k_gib;
        host.page_bytes = 4096;

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        req.ple_io = PleIoPreference::direct;
        const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::direct);
        SEPPIA_TEST_EQ(
            plan.ple_host_ram_bytes,
            mem::plan_host_table_cache_bytes(fp.aux_mmap_bytes, std::nullopt, host.mem).bytes);
    }
}

void test_choose_ple_ring_bytes_and_probe_parity() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_bf16_per_tok = std::size_t{q4::k_ple_embed_dim} * sizeof(uint16_t);

    SEPPIA_TEST_EQ(q4::plan_ple_ring(q4::PleRingBudget{}).ring_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(q4::plan_ple_ring(q4::PleRingBudget{}).max_stage_tokens, 0);

    const q4::PleRingPlan default_24g_2k = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 2048,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 24u * k_gib,
    });
    SEPPIA_TEST_EQ(default_24g_2k.ring_bytes, 8u * k_mib);
    SEPPIA_TEST_EQ(default_24g_2k.max_stage_tokens, 2048);

    const q4::PleRingPlan default_24g_16k = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 24u * k_gib,
    });
    SEPPIA_TEST_EQ(default_24g_16k.ring_bytes, 32u * k_mib);
    SEPPIA_TEST_EQ(default_24g_16k.max_stage_tokens, 8192);

    const q4::PleRingPlan high_96g_16k = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 96u * k_gib,
    });
    SEPPIA_TEST_EQ(high_96g_16k.ring_bytes, 64u * k_mib);
    SEPPIA_TEST_EQ(high_96g_16k.max_stage_tokens, 16384);

    const q4::PleRingPlan high_96g_wide = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = 4u * k_bf16_per_tok,
        .vram_bytes = 96u * k_gib,
    });
    SEPPIA_TEST_EQ(high_96g_wide.ring_bytes, 128u * k_mib);
    SEPPIA_TEST_EQ(high_96g_wide.max_stage_tokens, 8192);

    const q4::PleRingPlan unknown_vram = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 0u,
    });
    SEPPIA_TEST_EQ(unknown_vram.ring_bytes, q4::k_ple_ring_default_cap_bytes);

    const q4::PleRingPlan small_chunk = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 32,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 24u * k_gib,
    });
    SEPPIA_TEST_EQ(small_chunk.ring_bytes,
                   static_cast<std::size_t>(q4::k_max_step_rows) * k_bf16_per_tok);
    SEPPIA_TEST_EQ(small_chunk.max_stage_tokens, q4::k_max_step_rows);

    const q4::PleRingPlan huge_saturated = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = std::numeric_limits<std::size_t>::max(),
        .vram_bytes = 96u * k_gib,
    });
    SEPPIA_TEST_EQ(huge_saturated.ring_bytes,
                   std::numeric_limits<std::size_t>::max() - (q4::k_ple_ring_align_bytes - 1u));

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

    in.facts.vram_bytes = 24u * k_gib;
    const mem::ModelFootprint fp24 = q4::family().probe_footprint(in);
    const q4::PleRingPlan ring24 = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 24u * k_gib,
    });

    in.facts.vram_bytes = 96u * k_gib;
    const mem::ModelFootprint fp96 = q4::family().probe_footprint(in);
    const q4::PleRingPlan ring96 = q4::plan_ple_ring(q4::PleRingBudget{
        .chunk_tokens = 16384,
        .min_step_rows = q4::k_max_step_rows,
        .per_tok_bytes = k_bf16_per_tok,
        .vram_bytes = 96u * k_gib,
    });

    SEPPIA_TEST_CHECK(ring96.ring_bytes >= ring24.ring_bytes);
    SEPPIA_TEST_EQ(fp24.staged_aux_prefill_chunk_tokens, ring24.max_stage_tokens);
    SEPPIA_TEST_EQ(fp96.staged_aux_prefill_chunk_tokens, ring96.max_stage_tokens);
    SEPPIA_TEST_EQ(fp96.decode_scratch_bytes - fp24.decode_scratch_bytes,
                   2u * (ring96.ring_bytes - ring24.ring_bytes));
    SEPPIA_TEST_EQ(fp24.aux_pinned_ram_bytes,
                   q4::k_qwen4_base_pinned_ram_bytes + 2u * ring24.ring_bytes);
    SEPPIA_TEST_EQ(fp96.aux_pinned_ram_bytes,
                   q4::k_qwen4_base_pinned_ram_bytes + 2u * ring96.ring_bytes);

    for (weights::Storage storage :
         {weights::Storage::iq4_nl, weights::Storage::q4_1, weights::Storage::q8_0,
          weights::Storage::bf16, weights::Storage::f32, weights::Storage::fp8_e4m3}) {
        const q4::PleParams dims = q4::PleParams::dimensions(cfg);
        const std::size_t per_tok = q4::ple_staging_bytes_per_token(storage, cfg);
        SEPPIA_TEST_EQ(per_tok, static_cast<std::size_t>(dims.n_heads) *
                                    q4::storage_row_bytes(storage, dims.head_dim));
        const q4::PleRingPlan plan_18g = q4::plan_ple_ring(q4::PleRingBudget{
            .chunk_tokens = 16384,
            .min_step_rows = q4::k_max_step_rows,
            .per_tok_bytes = per_tok,
            .vram_bytes = 18u * k_gib,
        });
        SEPPIA_TEST_CHECK(plan_18g.ring_bytes >= q4::k_ple_ring_floor_bytes);
        SEPPIA_TEST_CHECK(plan_18g.ring_bytes <= q4::k_ple_ring_max_cap_bytes);
        SEPPIA_TEST_CHECK(plan_18g.max_stage_tokens >= q4::k_max_step_rows);
        const q4::PleRingPlan rt_idempotent = q4::plan_ple_ring(q4::PleRingBudget{
            .chunk_tokens = plan_18g.max_stage_tokens,
            .min_step_rows = q4::k_max_step_rows,
            .per_tok_bytes = per_tok,
            .vram_bytes = 18u * k_gib,
        });
        SEPPIA_TEST_EQ(rt_idempotent.max_stage_tokens, plan_18g.max_stage_tokens);
    }

    SEPPIA_TEST_EQ(q4::prefill_chunk_cap(16384, 6144, false), 6144);
    SEPPIA_TEST_EQ(q4::prefill_chunk_cap(16384, 6144, true), 16384);
    SEPPIA_TEST_EQ(q4::prefill_chunk_cap(4096, 6144, false), 4096);
    SEPPIA_TEST_EQ(q4::prefill_chunk_cap(4096, 0, false), 4096);
}

void test_plan_uva_slices_matrix() {
    constexpr std::array<weights::Storage, 10> k_ple_storages = {
        weights::Storage::f32,      weights::Storage::f16,  weights::Storage::bf16,
        weights::Storage::fp8_e4m3, weights::Storage::q4_0, weights::Storage::q4_1,
        weights::Storage::q5_0,     weights::Storage::q5_1, weights::Storage::q8_0,
        weights::Storage::iq4_nl,
    };
    for (weights::Storage st : k_ple_storages) {
        const std::size_t row_bytes = q4::storage_row_bytes(st, 128);
        const std::size_t total_rows = 4096u + 137u;
        const std::size_t max_slice = row_bytes * 700u;
        const weights::UvaSlicePlan plan = weights::plan_uva_slices(total_rows, row_bytes, max_slice);
        SEPPIA_TEST_CHECK(plan.valid);
        SEPPIA_TEST_CHECK(plan.slice_count >= 2u && plan.slice_count <= weights::k_max_uva_slices);
        SEPPIA_TEST_EQ(plan.rows_per_slice & (plan.rows_per_slice - 1u), std::size_t{0});
        SEPPIA_TEST_EQ(plan.row_mask, static_cast<uint64_t>(plan.rows_per_slice - 1u));
        SEPPIA_TEST_EQ(std::size_t{1} << plan.row_shift, plan.rows_per_slice);
        std::size_t sum_bytes = 0;
        for (std::size_t s = 0; s < plan.slice_count; ++s) {
            SEPPIA_TEST_CHECK(plan.slice_bytes[s] > 0u);
            SEPPIA_TEST_CHECK(plan.slice_bytes[s] <= max_slice);
            sum_bytes += plan.slice_bytes[s];
        }
        SEPPIA_TEST_EQ(sum_bytes, total_rows * row_bytes);
        SEPPIA_TEST_EQ(plan.total_bytes(), total_rows * row_bytes);

        const std::array<uint64_t, 6> check_rows = {
            0u, 1u, static_cast<uint64_t>(plan.rows_per_slice - 1u),
            static_cast<uint64_t>(plan.rows_per_slice),
            static_cast<uint64_t>(plan.rows_per_slice + 1u),
            static_cast<uint64_t>(total_rows - 1u),
        };
        for (uint64_t r : check_rows) {
            const uint32_t sl = static_cast<uint32_t>(r >> plan.row_shift);
            const uint64_t loc = r & plan.row_mask;
            SEPPIA_TEST_CHECK(sl < static_cast<uint32_t>(plan.slice_count));
            SEPPIA_TEST_EQ(static_cast<uint64_t>(sl) * plan.rows_per_slice + loc, r);
        }
    }

    for (weights::Storage k_st : {weights::Storage::q4_k, weights::Storage::iq4_xs}) {
        const auto rb = weights::storage_bytes(k_st, 256);
        SEPPIA_TEST_CHECK(rb.has_value());
        const weights::UvaSlicePlan plan = weights::plan_uva_slices(2000u, *rb, (*rb) * 512u);
        SEPPIA_TEST_CHECK(plan.valid);
        SEPPIA_TEST_EQ(plan.slice_count, std::size_t{4});
        SEPPIA_TEST_EQ(plan.rows_per_slice, std::size_t{512});
    }

    const weights::UvaSlicePlan single = weights::plan_uva_slices(100u, 256u, std::size_t{1} << 20);
    SEPPIA_TEST_CHECK(single.valid);
    SEPPIA_TEST_EQ(single.slice_count, std::size_t{1});
    SEPPIA_TEST_EQ(single.slice_bytes[0], std::size_t{25600});

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const weights::UvaSlicePlan large_10g =
        weights::plan_uva_slices(std::size_t{40} << 20, 256u, 2u * k_gib);
    SEPPIA_TEST_CHECK(large_10g.valid);
    SEPPIA_TEST_CHECK(large_10g.slice_count >= 5u &&
                      large_10g.slice_count <= weights::k_max_uva_slices);

    SEPPIA_TEST_CHECK(!weights::plan_uva_slices(0u, 256u, 4096u).valid);
    SEPPIA_TEST_CHECK(!weights::plan_uva_slices(100u, 0u, 4096u).valid);
    SEPPIA_TEST_CHECK(!weights::plan_uva_slices(100u, 256u, 128u).valid);
    SEPPIA_TEST_CHECK(!weights::plan_uva_slices(100000u, 256u, 256u).valid);
    SEPPIA_TEST_CHECK(
        !weights::plan_uva_slices(std::numeric_limits<std::size_t>::max(), 256u, 2u * k_gib).valid);
}

void test_dedup_row_ids_u64_matrix() {
    std::vector<uint64_t> empty_in;
    std::vector<uint64_t> empty_uniq;
    std::vector<uint16_t> empty_inv;
    SEPPIA_TEST_EQ(weights::dedup_row_ids_u64(empty_in, empty_uniq, empty_inv), std::size_t{0});

    ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    const std::array<int32_t, 8> tree_tokens = {
        42, pp.eos_token_id, pp.eos_token_id, 100, 100, pp.eos_token_id, 200, 100};
    const std::array<int8_t, 8> tree_parents = {-1, 0, 0, 1, 2, 0, 3, 2};
    const std::array<int32_t, 2> prev = {7, 9};
    const std::size_t n_rows = tree_tokens.size() * static_cast<std::size_t>(pp.n_heads);
    std::vector<int32_t> hashed(n_rows, 0);
    q4::hash_tokens(pp, tree_tokens, prev, hashed, tree_parents);

    std::vector<uint64_t> in_u64(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) {
        in_u64[i] = static_cast<uint64_t>(hashed[i]);
    }
    std::vector<uint64_t> uniq(n_rows, 0u);
    std::vector<uint16_t> inv(n_rows, 0u);
    const std::size_t u = weights::dedup_row_ids_u64(in_u64, uniq, inv);
    SEPPIA_TEST_CHECK(u > 0u && u < n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) {
        SEPPIA_TEST_CHECK(inv[i] < u);
        SEPPIA_TEST_EQ(uniq[inv[i]], in_u64[i]);
    }

    for (std::size_t worst_n : {std::size_t{128}, std::size_t{512}, std::size_t{1024},
                                std::size_t{1200}}) {
        std::vector<uint64_t> all_distinct(worst_n);
        for (std::size_t i = 0; i < worst_n; ++i) {
            all_distinct[i] = static_cast<uint64_t>(i) * 1000003u + 17u;
        }
        std::vector<uint64_t> out_u(worst_n, 0u);
        std::vector<uint16_t> out_inv(worst_n, 0u);
        const std::size_t got_u = weights::dedup_row_ids_u64(all_distinct, out_u, out_inv);
        SEPPIA_TEST_EQ(got_u, worst_n);
        for (std::size_t i = 0; i < worst_n; ++i) {
            SEPPIA_TEST_EQ(out_inv[i], static_cast<uint16_t>(i));
            SEPPIA_TEST_EQ(out_u[out_inv[i]], all_distinct[i]);
        }
    }

    std::vector<uint64_t> short_uniq(1);
    std::vector<uint16_t> short_inv(1);
    SEPPIA_TEST_EQ(weights::dedup_row_ids_u64(in_u64, short_uniq, inv), std::size_t{0});
    SEPPIA_TEST_EQ(weights::dedup_row_ids_u64(in_u64, uniq, short_inv), std::size_t{0});
}

void test_ple_mmap_fallback_note_and_ring_policy() {
    gpu::Facts discrete{};
    discrete.is_unified_memory = false;
    gpu::Facts uma{};
    uma.is_unified_memory = true;

    SEPPIA_TEST_CHECK(q4::should_note_ple_mmap_fallback(
        PleIoPreference::auto_pick, PleIoPreference::mmap, discrete));
    SEPPIA_TEST_CHECK(!q4::should_note_ple_mmap_fallback(
        PleIoPreference::auto_pick, PleIoPreference::mmap, uma));
    SEPPIA_TEST_CHECK(!q4::should_note_ple_mmap_fallback(
        PleIoPreference::mmap, PleIoPreference::mmap, discrete));
    SEPPIA_TEST_CHECK(!q4::should_note_ple_mmap_fallback(
        PleIoPreference::auto_pick, PleIoPreference::ram, discrete));
    SEPPIA_TEST_CHECK(!q4::should_note_ple_mmap_fallback(
        PleIoPreference::auto_pick, PleIoPreference::direct, discrete));

    SEPPIA_TEST_CHECK(!q4::needs_ple_staging_ring(false, false, 16384));
    SEPPIA_TEST_CHECK(!q4::needs_ple_staging_ring(true, true, 128));
    SEPPIA_TEST_CHECK(!q4::needs_ple_staging_ring(true, true, q4::k_ple_async_min_tokens - 1));
    SEPPIA_TEST_CHECK(q4::needs_ple_staging_ring(true, true, q4::k_ple_async_min_tokens));
    SEPPIA_TEST_CHECK(q4::needs_ple_staging_ring(true, false, 1));
}

void test_ple_staging_ring_state_machine_and_cancel_drain() {
    q4::PleStagingRing ring;
    SEPPIA_TEST_EQ(ring.active_slot(), 0);
    SEPPIA_TEST_EQ(ring.next_slot(), 1);
    SEPPIA_TEST_EQ(ring.acquire_prefetch_slot(), 0);
    SEPPIA_TEST_EQ(ring.acquire_prefetch_slot(), 1);
    SEPPIA_TEST_EQ(ring.acquire_prefetch_slot(), 0);

    ring.set_tree_spec_d2h_pending(1, true);
    SEPPIA_TEST_CHECK(ring.has_tree_spec_d2h_pending(1));
    SEPPIA_TEST_CHECK(!ring.has_tree_spec_d2h_pending(0));
    ring.set_tree_spec_d2h_pending(1, false);
    SEPPIA_TEST_CHECK(!ring.has_tree_spec_d2h_pending(1));

    ring.set_host_in_flight(1, true);
    ring.activate_slot(1, 8, 73, true);
    SEPPIA_TEST_EQ(ring.active_slot(), 1);
    SEPPIA_TEST_EQ(ring.next_slot(), 0);
    SEPPIA_TEST_CHECK(ring.is_host_in_flight(1));
    SEPPIA_TEST_EQ(ring.slot(1).staged_tree_rows, 8);
    SEPPIA_TEST_EQ(ring.slot(1).staged_unique_rows, 73);
    SEPPIA_TEST_CHECK(ring.slot(1).staged_deduped);

    ring.set_dev_in_use(1, true);
    ring.set_tree_spec_d2h_pending(0, true);
    std::array<int, 2> drained_counts{0, 0};
    ring.drain_all([&](int s, const q4::PleStagingSlotState& st) {
        if (s == 0) {
            SEPPIA_TEST_CHECK(st.tree_spec_d2h_pending);
        } else {
            SEPPIA_TEST_CHECK(st.host_in_flight && st.dev_in_use);
        }
        drained_counts[static_cast<std::size_t>(s)] += 1;
    });
    SEPPIA_TEST_EQ(drained_counts[0], 1);
    SEPPIA_TEST_EQ(drained_counts[1], 1);
    SEPPIA_TEST_EQ(ring.active_slot(), 0);
    SEPPIA_TEST_EQ(ring.acquire_prefetch_slot(), 0);
    SEPPIA_TEST_CHECK(!ring.is_host_in_flight(1));
    SEPPIA_TEST_CHECK(!ring.is_dev_in_use(1));
    SEPPIA_TEST_CHECK(!ring.has_tree_spec_d2h_pending(0));
}

void test_host_table_sliced_adopt_and_direct_release_tsan() {
    test::TempDir tmp("seppia_qwen4_ple_sliced_direct");
    constexpr int k_head_dim = 128;
    constexpr int k_rows = 300;
    const std::size_t row_bytes = static_cast<std::size_t>(k_head_dim) * sizeof(uint16_t);
    std::vector<std::byte> payload(row_bytes * static_cast<std::size_t>(k_rows));
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::byte>((i * 53u + 19u) & 0xFFu);
    }
    const std::filesystem::path st_path = tmp.child("ple_sliced.safetensors");
    const std::vector<weights::safetensors::WriteTensor> st = {
        {"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight",
         weights::Storage::bf16, {k_rows, k_head_dim}, payload},
    };
    weights::safetensors::write_file(st_path, st);

    q4::PleParams pp{};
    pp.layer_idx = 0;
    pp.ngram_size = 3;
    pp.heads_per_ngram = 4;
    pp.n_heads = 8;
    pp.embed_dim = 8 * k_head_dim;
    pp.head_dim = k_head_dim;
    pp.conv_k = 4;
    pp.total_rows = k_rows;

    const weights::checkpoint::Bundle bundle(st_path);
    q4::PleTable mmap_tbl;
    q4::PleTable sliced_tbl;
    q4::PleTable dir_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(mmap_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(sliced_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(q4::load_ple_table(dir_tbl, pp, bundle, false));

    const weights::UvaSlicePlan plan = weights::plan_uva_slices(k_rows, row_bytes, 16384u);
    SEPPIA_TEST_CHECK(plan.valid && plan.slice_count >= 5u);
    std::vector<std::vector<std::byte>> slice_backing(plan.slice_count);
    std::array<std::byte*, weights::k_max_uva_slices> slice_dsts{};
    std::array<uint64_t, weights::k_max_uva_slices> slice_rows{};
    std::array<weights::HostTable::ExternalSlice, weights::k_max_uva_slices> ext_slices{};
    for (std::size_t s = 0; s < plan.slice_count; ++s) {
        slice_backing[s].resize(plan.slice_bytes[s]);
        slice_dsts[s] = slice_backing[s].data();
        slice_rows[s] = static_cast<uint64_t>(plan.slice_rows[s]);
        ext_slices[s] = weights::HostTable::ExternalSlice{slice_backing[s].data(), slice_rows[s]};
    }
    sliced_tbl.host.copy_all_shards_to_slices(
        std::span<std::byte* const>(slice_dsts.data(), plan.slice_count),
        std::span<const uint64_t>(slice_rows.data(), plan.slice_count));
    sliced_tbl.host.adopt_external_slices(
        std::span<const weights::HostTable::ExternalSlice>(ext_slices.data(), plan.slice_count));
    SEPPIA_TEST_EQ(sliced_tbl.host.io_mode(), weights::HostTableIoMode::ram);

    const bool direct_ok =
        dir_tbl.host.enable_direct_io(std::size_t{32} << 10, "ple_direct_io_fallback");
    if (direct_ok && dir_tbl.host.is_unbuffered_direct()) {
        std::vector<std::byte> dummy(dir_tbl.host.total_bytes());
        SEPPIA_TEST_THROWS(dir_tbl.host.copy_all_shards_to(dummy.data()), std::runtime_error);
    }

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                std::vector<uint64_t> ids(24);
                std::vector<std::byte> ref(ids.size() * row_bytes);
                std::vector<std::byte> got_sliced(ids.size() * row_bytes);
                std::vector<std::byte> got_dir(ids.size() * row_bytes);
                gate.arrive_and_wait();
                for (int iter = 0; iter < 32; ++iter) {
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        ids[i] = static_cast<uint64_t>(
                            (t * 29 + iter * 13 + static_cast<int>(i) * 11) % k_rows);
                    }
                    mmap_tbl.host.gather_rows_u64(ids, ref.data());
                    sliced_tbl.host.gather_rows_u64(ids, got_sliced.data());
                    dir_tbl.host.gather_rows_u64(ids, got_dir.data());
                    if (std::memcmp(ref.data(), got_sliced.data(), ref.size()) != 0 ||
                        std::memcmp(ref.data(), got_dir.data(), ref.size()) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    SEPPIA_TEST_EQ(failures.load(), 0);
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4_ple", [] {
        test_ple_storage_row_bytes_matrix();
        test_ple_host_table_loads_q5_1_gguf();
        test_ple_hash_tree_parents_eos_image_and_corrupt_guards();
        test_ple_from_bundle_and_load_reject_corrupt_metadata();
        test_ple_io_modes_cache_clamp_and_prefetch_tsan();
        test_host_table_cache_ssot_pure_mem_and_planner_parity();
        test_choose_ple_ring_bytes_and_probe_parity();
        test_plan_uva_slices_matrix();
        test_dedup_row_ids_u64_matrix();
        test_ple_mmap_fallback_note_and_ring_policy();
        test_ple_staging_ring_state_machine_and_cancel_drain();
        test_host_table_sliced_adopt_and_direct_release_tsan();
    });
}
