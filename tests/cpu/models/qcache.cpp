#include "core/math.h"
#include "core/os.h"
#include "gguf_writer.h"
#include "models/inkling2/names.h"
#include "weights/qcache.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace seppia;

std::vector<std::byte> make_bytes(std::size_t n, uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>((seed + i * 31u) & 0xFFu);
    }
    return out;
}

std::vector<std::byte> make_scales(int rows, float base) {
    std::vector<float> vals(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) vals[static_cast<std::size_t>(i)] = base + 0.25f * static_cast<float>(i);
    std::vector<std::byte> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    return raw;
}

void test_keys_and_fingerprints() {
    test::TempDir tmp("qcache_fp");
    const auto gguf = tmp.child("model.gguf");
    test::write_text_file(gguf, "GGUF-dummy-v1");

    const uint64_t fp1 = weights::qcache::fingerprint(gguf);
    const uint64_t fp2 = weights::qcache::fingerprint(gguf);
    SEPPIA_TEST_EQ(fp1, fp2);

    const uint64_t k_int8 = weights::qcache::key(fp1, weights::QuantFormat::int8);
    const uint64_t k_fp8 = weights::qcache::key(fp1, weights::QuantFormat::fp8);
    SEPPIA_TEST_CHECK(k_int8 != k_fp8);
    SEPPIA_TEST_EQ(k_int8, weights::qcache::key(fp2, weights::QuantFormat::int8));

    test::write_text_file(gguf, "GGUF-dummy-v2-longer-content");
    const uint64_t fp3 = weights::qcache::fingerprint(gguf);
    SEPPIA_TEST_CHECK(fp3 != fp1);

    const auto st_dir = tmp.child("safetensors_model");
    test::write_text_file(st_dir / "model-00001.safetensors", "shard-one");
    test::write_text_file(st_dir / "model-00002.safetensors", "shard-two");
    const uint64_t st_fp1 = weights::qcache::fingerprint(st_dir);
    const uint64_t st_fp2 = weights::qcache::fingerprint(st_dir);
    SEPPIA_TEST_EQ(st_fp1, st_fp2);
    SEPPIA_TEST_CHECK(st_fp1 != fp3);
}

void test_round_trip_and_atomic_overwrite() {
    test::TempDir tmp("qcache_rt");
    const uint64_t k = weights::qcache::key(0x123456789abcdef0ULL, weights::QuantFormat::int8);
    const auto file_path = weights::qcache::path(tmp.path(), k);

    const auto wproj_q = make_bytes(16 * 32, 7);
    const auto wproj_s = make_scales(16, 0.5f);
    const auto wo_q = make_bytes(8 * 16, 42);
    const auto wo_s = make_scales(8, 1.0f);
    const auto unembed_q = make_bytes(12 * 16, 99);
    const auto unembed_s = make_scales(12, 2.0f);

    const std::vector<weights::qcache::TensorBlob> blobs = {
        {static_cast<uint32_t>(models::inkling2::TensorRole::attn_wproj), 0, weights::QuantFormat::int8, 16, 32, wproj_q, wproj_s},
        {static_cast<uint32_t>(models::inkling2::TensorRole::attn_wo), 0, weights::QuantFormat::fp8, 8, 16, wo_q, wo_s},
        {static_cast<uint32_t>(models::inkling2::TensorRole::unembed), -1, weights::QuantFormat::int8, 12, 16, unembed_q, unembed_s},
    };

    SEPPIA_TEST_CHECK(weights::qcache::save(file_path, k, blobs));

    {
        const auto loaded = weights::qcache::load(file_path, k);
        SEPPIA_TEST_CHECK(loaded.has_value());
        SEPPIA_TEST_EQ(loaded->size(), std::size_t{3});
        SEPPIA_TEST_EQ(loaded->cache_key(), k);

        const auto* e0 = loaded->find(static_cast<uint32_t>(models::inkling2::TensorRole::attn_wproj), 0);
        SEPPIA_TEST_CHECK(e0 != nullptr);
        SEPPIA_TEST_EQ(e0->rows, 16);
        SEPPIA_TEST_EQ(e0->cols, 32);
        SEPPIA_TEST_CHECK(e0->format == weights::QuantFormat::int8);
        SEPPIA_TEST_EQ(e0->data_bytes, wproj_q.size());
        SEPPIA_TEST_EQ(e0->scales_bytes, wproj_s.size());
        SEPPIA_TEST_EQ(e0->data_offset_bytes % weights::qcache::k_blob_align_bytes, uint64_t{0});
        SEPPIA_TEST_EQ(e0->scales_offset_bytes % weights::qcache::k_blob_align_bytes, uint64_t{0});
        SEPPIA_TEST_CHECK(std::memcmp(e0->data, wproj_q.data(), wproj_q.size()) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(e0->scales, wproj_s.data(), wproj_s.size()) == 0);

        const auto* e2 = loaded->find(static_cast<uint32_t>(models::inkling2::TensorRole::unembed), -1);
        SEPPIA_TEST_CHECK(e2 != nullptr);
        SEPPIA_TEST_CHECK(std::memcmp(e2->data, unembed_q.data(), unembed_q.size()) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(e2->scales, unembed_s.data(), unembed_s.size()) == 0);
        SEPPIA_TEST_CHECK(loaded->find(static_cast<uint32_t>(models::inkling2::TensorRole::attn_wo), 5) == nullptr);
    }

    const auto v2_q = make_bytes(16 * 32, 200);
    const auto v2_s = make_scales(16, 9.0f);
    const std::vector<weights::qcache::TensorBlob> v2_blobs = {
        {static_cast<uint32_t>(models::inkling2::TensorRole::attn_wproj), 0, weights::QuantFormat::int8, 16, 32, v2_q, v2_s},
    };
    SEPPIA_TEST_CHECK(weights::qcache::save(file_path, k, v2_blobs));

    const auto loaded2 = weights::qcache::load(file_path, k);
    SEPPIA_TEST_CHECK(loaded2.has_value());
    SEPPIA_TEST_EQ(loaded2->size(), std::size_t{1});
    const auto* e0_v2 = loaded2->find(static_cast<uint32_t>(models::inkling2::TensorRole::attn_wproj), 0);
    SEPPIA_TEST_CHECK(e0_v2 != nullptr);
    SEPPIA_TEST_CHECK(std::memcmp(e0_v2->data, v2_q.data(), v2_q.size()) == 0);

    for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
        SEPPIA_TEST_CHECK(entry.path().filename().string().find(".tmp.") == std::string::npos);
    }
}

void test_invalidation_cases() {
    test::TempDir tmp("qcache_inv");
    const uint64_t k = weights::qcache::key(0xabcdef0123456789ULL, weights::QuantFormat::fp8);
    const auto file_path = weights::qcache::path(tmp.path(), k);
    const auto q = make_bytes(8 * 16, 3);
    const auto s = make_scales(8, 1.0f);
    const std::vector<weights::qcache::TensorBlob> blobs = {
        {static_cast<uint32_t>(models::inkling2::TensorRole::attn_wo), 1, weights::QuantFormat::fp8, 8, 16, q, s},
    };
    SEPPIA_TEST_CHECK(weights::qcache::save(file_path, k, blobs));

    SEPPIA_TEST_CHECK(!weights::qcache::load(file_path, k ^ 1u).has_value());

    const auto original = os::read_file(file_path);
    auto write_corrupt = [&](const std::filesystem::path& dst, std::vector<std::byte> bytes) {
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };

    {
        auto bad_magic = original;
        bad_magic[0] = static_cast<std::byte>('X');
        const auto p = tmp.child("bad_magic.qcache");
        write_corrupt(p, std::move(bad_magic));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        auto bad_ver = original;
        uint32_t ver = weights::qcache::k_version + 1;
        std::memcpy(bad_ver.data() + 4, &ver, sizeof(ver));
        const auto p = tmp.child("bad_ver.qcache");
        write_corrupt(p, std::move(bad_ver));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        auto bad_hdr = original;
        uint32_t hdr_sz = sizeof(weights::qcache::Header) + 8;
        std::memcpy(bad_hdr.data() + 8, &hdr_sz, sizeof(hdr_sz));
        const auto p = tmp.child("bad_hdr.qcache");
        write_corrupt(p, std::move(bad_hdr));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        auto trunc = original;
        trunc.resize(trunc.size() - 16);
        const auto p = tmp.child("trunc.qcache");
        write_corrupt(p, std::move(trunc));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        auto bad_rec_off = original;
        weights::qcache::EntryRecord rec{};
        std::memcpy(&rec, bad_rec_off.data() + sizeof(weights::qcache::Header), sizeof(rec));
        rec.data_offset_bytes = original.size() + 64u;
        std::memcpy(bad_rec_off.data() + sizeof(weights::qcache::Header), &rec, sizeof(rec));
        const auto p = tmp.child("bad_rec_off.qcache");
        write_corrupt(p, std::move(bad_rec_off));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        auto bad_rec_sz = original;
        weights::qcache::EntryRecord rec{};
        std::memcpy(&rec, bad_rec_sz.data() + sizeof(weights::qcache::Header), sizeof(rec));
        rec.data_bytes = std::numeric_limits<uint64_t>::max() - 32u;
        std::memcpy(bad_rec_sz.data() + sizeof(weights::qcache::Header), &rec, sizeof(rec));
        const auto p = tmp.child("bad_rec_sz.qcache");
        write_corrupt(p, std::move(bad_rec_sz));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    {
        const auto extra1 = tmp.child("extra1.gguf");
        const auto extra2 = tmp.child("extra2.gguf");
        test::write_text_file(extra1, "extra-a");
        test::write_text_file(extra2, "extra-b");
        const auto base_m = tmp.child("base_m.gguf");
        test::write_text_file(base_m, "base-model");
        const std::array<std::filesystem::path, 1> e1 = {extra1};
        const std::array<std::filesystem::path, 1> e2 = {extra2};
        const uint64_t fp_base = weights::qcache::fingerprint(base_m);
        const uint64_t fp_e1 = weights::qcache::fingerprint(base_m, e1);
        const uint64_t fp_e2 = weights::qcache::fingerprint(base_m, e2);
        SEPPIA_TEST_CHECK(fp_base != fp_e1 && fp_e1 != fp_e2);
        const uint64_t kp1 = weights::qcache::key(fp_e1, uint64_t{0x1111ULL});
        const uint64_t kp2 = weights::qcache::key(fp_e1, uint64_t{0x2222ULL});
        SEPPIA_TEST_CHECK(kp1 != kp2);
    }
    {
        auto bitflip = original;
        bitflip.back() ^= std::byte{0x01};
        const auto p = tmp.child("payload_bitflip.qcache");
        write_corrupt(p, std::move(bitflip));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
    for (const uint32_t bad_fmt : {uint32_t{0xDEAD000Cu}, uint32_t{0x103u},
                                   static_cast<uint32_t>(weights::k_quant_format_count)}) {
        auto bad = original;
        SEPPIA_TEST_CHECK(bad.size() >= sizeof(weights::qcache::Header) + sizeof(weights::qcache::EntryRecord));
        if (bad.size() < sizeof(weights::qcache::Header) + sizeof(weights::qcache::EntryRecord)) {
            continue;
        }
        weights::qcache::Header hdr{};
        weights::qcache::EntryRecord rec{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        std::memcpy(&rec, bad.data() + sizeof(hdr), sizeof(rec));
        rec.format = bad_fmt;
        std::memcpy(bad.data() + sizeof(hdr), &rec, sizeof(rec));
        hdr.payload_checksum =
            math::checksum64(bad.data() + sizeof(hdr), bad.size() - sizeof(hdr));
        std::memcpy(bad.data(), &hdr, sizeof(hdr));
        const auto p = tmp.child("bad_fmt_" + std::to_string(bad_fmt) + ".qcache");
        write_corrupt(p, std::move(bad));
        SEPPIA_TEST_CHECK(!weights::qcache::load(p, k).has_value());
    }
}

void test_readonly_and_env_defaults() {
    test::TempDir tmp("qcache_ro");
    const uint64_t k = weights::qcache::key(0x55aa55aaULL, weights::QuantFormat::int8);
    const auto q = make_bytes(4 * 8, 11);
    const auto s = make_scales(4, 0.25f);
    const std::vector<weights::qcache::TensorBlob> blobs = {
        {static_cast<uint32_t>(models::inkling2::TensorRole::attn_wo), 0, weights::QuantFormat::int8, 4, 8, q, s},
    };

    const auto blocker = tmp.child("not_a_dir");
    test::write_text_file(blocker, "file");
    SEPPIA_TEST_CHECK(!weights::qcache::save(blocker / "cache.qcache", k, blobs));

#if !defined(_WIN32)
    if (::geteuid() != 0) {
        const auto ro_dir = tmp.child("readonly_dir");
        std::filesystem::create_directories(ro_dir);
        ::chmod(ro_dir.c_str(), 0555);
        const bool ok = weights::qcache::save(weights::qcache::path(ro_dir, k), k, blobs);
        ::chmod(ro_dir.c_str(), 0755);
        SEPPIA_TEST_CHECK(!ok);
        SEPPIA_TEST_CHECK(!weights::qcache::load(weights::qcache::path(ro_dir, k), k).has_value());
    }
#endif

    {
        test::ScopedEnv e_custom("SEPPIA_QCACHE_DIR", "/tmp/seppia-custom-qcache");
        SEPPIA_TEST_EQ(weights::qcache::default_dir().string(), std::string("/tmp/seppia-custom-qcache"));
    }
    {
        test::ScopedEnv e_custom("SEPPIA_QCACHE_DIR", nullptr);
        test::ScopedEnv e_home("HOME", "/tmp/seppia-home-test");
        SEPPIA_TEST_EQ(weights::qcache::default_dir(),
                       std::filesystem::path("/tmp/seppia-home-test") / ".cache" / "seppia" / "qcache");
    }
}

void test_unicode_paths() {
    test::TempDir tmp("qcache_u8");
    const std::string utf8_name =
        "\xE6\xA8\xA1\xE5\x9E\x8B_\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88_\xF0\x9F\x94\xA5_caf\xC3\xA9.safetensors";
    const std::filesystem::path u8_path = tmp.path() / os::path_from_utf8(utf8_name);
    SEPPIA_TEST_EQ(os::path_utf8(u8_path.filename()), utf8_name);
    test::write_text_file(u8_path, "weights");
    const uint64_t fp = weights::qcache::fingerprint(tmp.path());
    SEPPIA_TEST_CHECK(fp != 0);
}

void test_split_gguf_partial_trailing_override() {
    test::TempDir tmp("qcache_partial_trailing");
    const auto shard1 = tmp.child("demo-00001-of-00002.gguf");
    const auto ple_a = tmp.child("ple_a.gguf");
    const auto ple_b = tmp.child("ple_b.gguf");
    auto write_min_gguf = [](const std::filesystem::path& p, uint32_t split_count, float val) {
        test::GgufWriter w;
        const bool is_split = split_count > 1u;
        w.header(1, is_split ? 4 : 1);
        w.kv_str("general.architecture", "qwen35");
        if (is_split) {
            w.kv_u32("split.no", 0);
            w.kv_u32("split.count", split_count);
            w.kv_u32("split.tensors.count", 2);
        }
        const std::array<float, 2> vals = {val, val + 1.0f};
        w.add_f32_tensor("t0", {2}, vals);
        w.emit_tensors();
        w.write_to(p);
    };
    write_min_gguf(shard1, 2, 1.0f);
    write_min_gguf(ple_a, 1, 2.0f);
    write_min_gguf(ple_b, 1, 3.0f);

    const std::array<std::filesystem::path, 1> extras_a = {ple_a};
    const std::array<std::filesystem::path, 1> extras_b = {ple_b};

    SEPPIA_TEST_THROWS((void)weights::qcache::fingerprint(shard1, extras_a, false), std::exception);
    const uint64_t fp_a = weights::qcache::fingerprint(shard1, extras_a, true);
    const uint64_t fp_a2 = weights::qcache::fingerprint(shard1, extras_a, true);
    const uint64_t fp_b = weights::qcache::fingerprint(shard1, extras_b, true);
    SEPPIA_TEST_CHECK(fp_a != 0);
    SEPPIA_TEST_EQ(fp_a, fp_a2);
    SEPPIA_TEST_CHECK(fp_a != fp_b);
}

}

int main() {
    return seppia::test::run("models_qcache", [] {
        test_keys_and_fingerprints();
        test_round_trip_and_atomic_overwrite();
        test_invalidation_cases();
        test_readonly_and_env_defaults();
        test_unicode_paths();
        test_split_gguf_partial_trailing_override();
    });
}
