#include "core/os.h"
#include "tier/disk.h"

#include "core/fault.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <latch>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::tier;

Fingerprint make_fp(uint64_t model_hash = 0x1122334455667788ULL) {
    Fingerprint fp{};
    fp.model_hash = model_hash;
    fp.policy_hash = 0xaabbccddeeff0011ULL;
    fp.edit_hash = 0x42;
    fp.drafter_hash = 0x99;
    fp.kv_format = kv::Format::int8;
    fp.layout_version = 1;
    return fp;
}

Entry make_entry(std::initializer_list<int32_t> tokens, std::initializer_list<int32_t> draft = {}) {
    return Entry{std::vector<int32_t>(tokens), std::vector<int32_t>(draft)};
}

std::vector<std::byte> make_blob(std::size_t n, uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>((seed + i * 17u) & 0xFFu);
    }
    return out;
}

std::size_t count_kv_files(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") ++n;
    }
    return n;
}

std::filesystem::path first_kv_file(const std::filesystem::path& dir) {
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") return entry.path();
    }
    throw std::runtime_error("no .kv file in " + os::path_utf8(dir));
}

void test_round_trip_and_prefix() {
    test::TempDir tmp("disk_rt");
    auto store = disk::open(tmp.path(), 4096, make_fp());
    SEPPIA_TEST_CHECK(store->kind() == Kind::disk);

    const auto blob_a = make_blob(256, 5);
    const auto id_a = store->park_bytes(make_entry({10, 20, 30}, {7, 8}), blob_a);
    SEPPIA_TEST_CHECK(id_a.has_value());
    SEPPIA_TEST_CHECK((*id_a & (uint64_t{1} << 63)) == 0);

    const auto m = store->meta(*id_a);
    SEPPIA_TEST_CHECK(m != nullptr);
    SEPPIA_TEST_CHECK(m->resident == Location::disk);
    SEPPIA_TEST_EQ(m->payload_bytes, blob_a.size());
    SEPPIA_TEST_EQ(m->entry.drafter_context.size(), std::size_t{2});

    std::vector<std::byte> out(blob_a.size());
    SEPPIA_TEST_CHECK(store->restore_bytes(*id_a, out));
    SEPPIA_TEST_CHECK(std::memcmp(out.data(), blob_a.data(), blob_a.size()) == 0);

    std::vector<std::byte> wrong_sz(128);
    SEPPIA_TEST_THROWS(store->restore_bytes(*id_a, wrong_sz), std::invalid_argument);

    const std::vector<int32_t> exact = {10, 20, 30};
    const auto exact_hit = store->find_prefix(exact, 2);
    SEPPIA_TEST_CHECK(exact_hit.has_value());
    SEPPIA_TEST_EQ(exact_hit->id, *id_a);
    SEPPIA_TEST_EQ(exact_hit->matched_tokens, 3);
    SEPPIA_TEST_CHECK(exact_hit->resident == Location::disk);

    const std::vector<int32_t> ext = {10, 20, 30, 40};
    const auto hit = store->find_prefix(ext, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *id_a);
    SEPPIA_TEST_EQ(hit->matched_tokens, 3);
    SEPPIA_TEST_CHECK(hit->resident == Location::disk);
    SEPPIA_TEST_CHECK(!store->find_prefix(ext, 4).has_value());

    const auto st = store->stats();
    SEPPIA_TEST_CHECK(!st.host.has_value());
    SEPPIA_TEST_CHECK(st.disk.has_value());
    SEPPIA_TEST_EQ(st.disk->slots_used, 1);
    SEPPIA_TEST_EQ(st.disk->used_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(st.disk->budget_bytes, std::size_t{4096});

    store->remove(*id_a);
    SEPPIA_TEST_CHECK(store->meta(*id_a) == nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
}

void test_lru_eviction_and_supersede() {
    test::TempDir tmp("disk_lru");
    auto store = disk::open(tmp.path(), 512, make_fp());

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);

    const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
    const auto id2 = store->park_bytes(make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    std::vector<std::byte> read_buf(200);
    SEPPIA_TEST_CHECK(store->restore_bytes(*id1, read_buf));

    const auto id3 = store->park_bytes(make_entry({7, 8, 9}), b3);
    SEPPIA_TEST_CHECK(id3.has_value());

    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{400});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    const auto oversized = make_blob(1024, 9);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({99, 100}), oversized).has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);

    SEPPIA_TEST_CHECK(store->restore_bytes(*id1, read_buf));
    const auto b1_ext = make_blob(250, 11);
    const auto id1_ext = store->park_bytes(make_entry({1, 2, 3, 4, 5}), b1_ext);
    SEPPIA_TEST_CHECK(id1_ext.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id1_ext) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{450});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
}

void test_persistence_across_reopen() {
    test::TempDir tmp("disk_reopen");
    const Fingerprint fp = make_fp(0xdeadbeefcafe0001ULL);
    const auto b1 = make_blob(300, 21);
    const auto b2 = make_blob(300, 42);

    {
        auto store = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_CHECK(store->park_bytes(make_entry({11, 22, 33}, {99}), b1).has_value());
        SEPPIA_TEST_CHECK(store->park_bytes(make_entry({44, 55, 66}, {88}), b2).has_value());
    }

    {
        std::ofstream stale(tmp.child("stale.kv.tmp.123.0"), std::ios::binary);
        stale << "partial";
    }

    {
        auto other = disk::open(tmp.path(), 1024, make_fp(0x9999999999999999ULL));
        SEPPIA_TEST_EQ(other->stats().disk->slots_used, 0);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(tmp.child("stale.kv.tmp.123.0")));
    }

    {
        auto reopened = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, std::size_t{600});

        const std::vector<int32_t> p1 = {11, 22, 33, 77};
        const auto m1 = reopened->find_prefix(p1, 2);
        SEPPIA_TEST_CHECK(m1.has_value());
        std::vector<std::byte> out1(b1.size());
        SEPPIA_TEST_CHECK(reopened->restore_bytes(m1->id, out1));
        SEPPIA_TEST_CHECK(std::memcmp(out1.data(), b1.data(), b1.size()) == 0);
        const auto meta1 = reopened->meta(m1->id);
        SEPPIA_TEST_CHECK(meta1 != nullptr && meta1->entry.drafter_context == std::vector<int32_t>{99});

        const std::vector<int32_t> p2 = {44, 55, 66, 77};
        const auto m2 = reopened->find_prefix(p2, 2);
        SEPPIA_TEST_CHECK(m2.has_value());
        std::vector<std::byte> out2(b2.size());
        SEPPIA_TEST_CHECK(reopened->restore_bytes(m2->id, out2));
        SEPPIA_TEST_CHECK(std::memcmp(out2.data(), b2.data(), b2.size()) == 0);
    }

    {
        auto tight = disk::open(tmp.path(), 350, fp);
        SEPPIA_TEST_EQ(tight->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(tight->stats().disk->used_bytes, std::size_t{300});
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
        tight->clear();
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
    }
}

void expect_blob(Store& store, uint64_t id, std::span<const std::byte> expected) {
    std::vector<std::byte> out(expected.size());
    SEPPIA_TEST_CHECK(store.restore_bytes(id, out));
    SEPPIA_TEST_CHECK(std::equal(out.begin(), out.end(), expected.begin(), expected.end()));
}

void test_warmed_prefix_survives_conversation_parking() {
    test::TempDir tmp("disk_warm");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 512, fp);

    auto warm = make_entry({10, 20, 30}, {7, 8});
    warm.warmed_prefix = true;
    const auto warm_blob = make_blob(128, 1);
    const auto chat_blob = make_blob(256, 2);
    const auto warm_id = store->park_bytes(warm, warm_blob);
    SEPPIA_TEST_CHECK(warm_id.has_value());
    const auto chat_a = store->park_bytes(make_entry({10, 20, 30, 40}), chat_blob);
    SEPPIA_TEST_CHECK(chat_a.has_value());

    const std::vector<int32_t> chat_b_prompt{10, 20, 30, 50};
    const auto hit = store->find_prefix(chat_b_prompt, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *warm_id);
    SEPPIA_TEST_EQ(hit->matched_tokens, 3);

    const auto chat_b = store->park_bytes(make_entry({10, 20, 30, 50}), chat_blob);
    SEPPIA_TEST_CHECK(chat_b.has_value());
    SEPPIA_TEST_CHECK(store->meta(*chat_a) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*warm_id) != nullptr);

    const auto exact = store->park_bytes(make_entry({10, 20, 30}), warm_blob);
    SEPPIA_TEST_CHECK(exact.has_value());
    SEPPIA_TEST_EQ(*exact, *warm_id);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    const auto too_large = make_blob(400, 3);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({10, 20, 30, 60}), too_large));
    SEPPIA_TEST_CHECK(store->meta(*chat_b) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{384});

    store.reset();
    auto reopened = disk::open(tmp.path(), 384, fp);
    const std::vector<int32_t> chat_c_prompt{10, 20, 30, 60};
    const auto recovered = reopened->find_prefix(chat_c_prompt, 2);
    SEPPIA_TEST_CHECK(recovered.has_value());
    SEPPIA_TEST_EQ(recovered->matched_tokens, 3);
    SEPPIA_TEST_CHECK(reopened->meta(recovered->id)->entry.warmed_prefix);
    expect_blob(*reopened, recovered->id, warm_blob);
}

void test_warming_replaces_exact_conversation() {
    test::TempDir tmp("disk_warm_exact");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 512, fp);

    auto entry = make_entry({10, 20, 30});
    const auto ordinary_blob = make_blob(192, 1);
    const auto ordinary = store->park_bytes(entry, ordinary_blob);
    SEPPIA_TEST_CHECK(ordinary.has_value());
    const auto ordinary_path = first_kv_file(tmp.path());
    const auto backup = tmp.child("backup");
    std::filesystem::copy_file(ordinary_path, backup);

    entry.warmed_prefix = true;
    const auto warm_blob = make_blob(128, 2);
    const auto warm = store->park_bytes(entry, warm_blob);
    SEPPIA_TEST_CHECK(warm.has_value());
    SEPPIA_TEST_CHECK(store->meta(*ordinary) == nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, warm_blob.size());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    store.reset();
    std::filesystem::rename(backup, ordinary_path);
    {
        auto reopened = disk::open(tmp.path(), 512, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, warm_blob.size());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
    }
    auto reopened = disk::open(tmp.path(), warm_blob.size(), fp);
    SEPPIA_TEST_CHECK(!reopened->park_bytes(make_entry({40, 50}), make_blob(1, 3)));
    const auto hit = reopened->find_prefix(entry.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_CHECK(reopened->meta(hit->id)->entry.warmed_prefix);
    expect_blob(*reopened, hit->id, warm_blob);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
}

void test_failed_eviction_does_not_publish() {
    test::TempDir tmp("disk_evict_failure");
    auto store = disk::open(tmp.path(), 128, make_fp());
    const auto blob = make_blob(128, 1);
    const auto first = store->park_bytes(make_entry({10, 20}), blob);
    SEPPIA_TEST_CHECK(first.has_value());
    const auto first_path = first_kv_file(tmp.path());
    const auto backup = tmp.child("backup");
    std::filesystem::rename(first_path, backup);
    std::filesystem::create_directory(first_path);
    std::ofstream(first_path / "blocker").put('x');

    const auto next = make_entry({30, 40});
    SEPPIA_TEST_CHECK(!store->park_bytes(next, blob));
    SEPPIA_TEST_CHECK(store->meta(*first) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});

    std::filesystem::remove(first_path / "blocker");
    std::filesystem::remove(first_path);
    std::filesystem::rename(backup, first_path);
    SEPPIA_TEST_CHECK(store->park_bytes(next, blob).has_value());
    SEPPIA_TEST_CHECK(store->meta(*first) == nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
}

void test_failed_write_after_eviction() {
    test::TempDir tmp("disk_write_failure");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 128, fp);
    const auto blob = make_blob(128, 1);
    const auto next = make_entry({30, 40});
    const auto probe = store->park_bytes(next, blob);
    SEPPIA_TEST_CHECK(probe.has_value());
    const auto target = first_kv_file(tmp.path());
    store->remove(*probe);
    std::filesystem::create_directory(target);

    const auto first = store->park_bytes(make_entry({10, 20}), blob);
    SEPPIA_TEST_CHECK(first.has_value());
    SEPPIA_TEST_CHECK(!store->park_bytes(next, blob));
    SEPPIA_TEST_CHECK(store->meta(*first) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());
    expect_blob(*store, *first, blob);
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
        SEPPIA_TEST_CHECK(os::path_utf8(entry.path().filename()).find(".tmp.") == std::string::npos);
    }

    std::filesystem::remove(target);
    SEPPIA_TEST_CHECK(store->park_bytes(next, blob).has_value());
    store.reset();
    auto reopened = disk::open(tmp.path(), 128, fp);
    SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
    SEPPIA_TEST_CHECK(reopened->find_prefix(next.tokens, 1).has_value());
}

void test_failed_warm_replacement_keeps_snapshot() {
    test::TempDir tmp("disk_warm_replace_failure");
    const auto fp = make_fp();
    const auto original = make_blob(128, 1);
    const auto replacement = make_blob(original.size(), 2);
    auto entry = make_entry({10, 20, 30});
    entry.warmed_prefix = true;
    {
        auto store = disk::open(tmp.path(), original.size(), fp);
        const auto first = store->park_bytes(entry, original);
        SEPPIA_TEST_CHECK(first.has_value());
    }

    auto failing = disk::open(tmp.path(), original.size(), fp);
    const auto loaded = failing->find_prefix(entry.tokens, 1);
    SEPPIA_TEST_CHECK(loaded.has_value());
    {
        fault::Scope inject(fault::Point::disk_eio);
        SEPPIA_TEST_CHECK(!failing->park_bytes(entry, replacement));
    }
    SEPPIA_TEST_EQ(failing->stats().disk->used_bytes, original.size());
    expect_blob(*failing, loaded->id, original);

    failing.reset();
    auto reopened = disk::open(tmp.path(), original.size(), fp);
    const auto hit = reopened->find_prefix(entry.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    expect_blob(*reopened, hit->id, original);

    const auto second = reopened->park_bytes(entry, replacement);
    SEPPIA_TEST_CHECK(second.has_value());
    SEPPIA_TEST_CHECK(reopened->meta(hit->id) == nullptr);
    expect_blob(*reopened, *second, replacement);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
    SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, replacement.size());
}

void test_unremovable_snapshot_does_not_hide_shorter_prefix() {
    test::TempDir tmp("disk_unremovable_snapshot");
    const auto blob = make_blob(128, 1);
    auto store = disk::open(tmp.path(), 2 * blob.size(), make_fp());
    const auto longer = make_entry({10, 20, 30});
    const auto bad = store->park_bytes(longer, blob);
    SEPPIA_TEST_CHECK(bad.has_value());
    const auto bad_path = first_kv_file(tmp.path());
    auto warm = make_entry({10, 20});
    warm.warmed_prefix = true;
    const auto good = store->park_bytes(warm, blob);
    SEPPIA_TEST_CHECK(good.has_value());

    std::filesystem::remove(bad_path);
    std::filesystem::create_directory(bad_path);
    const auto blocker = bad_path / "blocker";
    std::ofstream(blocker).put('x');

    std::vector<std::byte> out(blob.size());
    SEPPIA_TEST_CHECK(!store->restore_bytes(*bad, out));
    SEPPIA_TEST_CHECK(store->meta(*bad) == nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());
    const auto hit = store->find_prefix(longer.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *good);
    expect_blob(*store, hit->id, blob);

    std::filesystem::remove(blocker);
    store->remove(*bad);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(bad_path));
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());
}

void test_layout_v3_metadata_and_corruption() {
    seppia::test::TempDir tmp("tier_disk_v3");
    Fingerprint fp{};
    SEPPIA_TEST_EQ(fp.layout_version, uint32_t{5});
    fp.model_hash = 0x1122334455667788ULL;
    fp.policy_hash = 0x2233445566778899ULL;
    fp.kv_format = kv::Format::seal2;

    const std::vector<int32_t> rt_meta{0x5134434B, 1, 3, 0, 0, 3, 3, 11, 22, 33};
    Entry e{{11, 22, 33}, {7}, rt_meta};
    const auto blob = make_blob(256, 9);
    {
        auto store = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_CHECK(store->park_bytes(e, blob).has_value());
    }

    Fingerprint fp_v2 = fp;
    fp_v2.layout_version = 2;
    {
        auto old_store = disk::open(tmp.path(), 4096, fp_v2);
        SEPPIA_TEST_EQ(old_store->stats().disk->slots_used, 0);
    }

    {
        auto reopened = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
        const std::vector<int32_t> exact{11, 22, 33};
        const auto m = reopened->find_prefix(exact, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        const auto meta = reopened->meta(m->id);
        SEPPIA_TEST_CHECK(meta != nullptr);
        SEPPIA_TEST_CHECK(meta->entry.runtime_metadata == rt_meta);
        SEPPIA_TEST_CHECK(meta->entry.drafter_context == std::vector<int32_t>{7});
    }

    std::filesystem::path kv_file;
    for (const auto& it : std::filesystem::directory_iterator(tmp.path())) {
        if (it.is_regular_file() && it.path().extension() == ".kv") kv_file = it.path();
    }
    SEPPIA_TEST_CHECK(!kv_file.empty());

    std::string raw;
    {
        std::ifstream in(kv_file, std::ios::binary);
        raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    SEPPIA_TEST_CHECK(raw.size() > 88u + 4u);

    {
        std::string trunc = raw.substr(0, raw.size() - 4);
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(trunc.data(), static_cast<std::streamsize>(trunc.size()));
    }
    {
        auto bad_trunc = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(bad_trunc->stats().disk->slots_used, 0);
    }

    {
        std::string huge_meta = raw;
        const uint64_t bad_count = (uint64_t{1} << 20) + 1u;
        for (std::size_t i = 0; i < 8; ++i) {
            huge_meta[64 + i] = static_cast<char>((bad_count >> (i * 8)) & 0xFFu);
        }
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(huge_meta.data(), static_cast<std::streamsize>(huge_meta.size()));
    }
    {
        auto bad_hdr = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(bad_hdr->stats().disk->slots_used, 0);
    }
}

void test_protected_id_survives_park() {
    test::TempDir tmp("disk_prot");
    auto store = disk::open(tmp.path(), 512, make_fp());

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);
    const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
    const auto id2 = store->park_bytes(make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());

    const auto id3 = store->park_bytes(make_entry({7, 8, 9}), b3, *id1);
    SEPPIA_TEST_CHECK(id3.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    expect_blob(*store, *id1, b1);

    const auto id_sup = store->park_bytes(make_entry({1, 2, 3, 4}), b2, *id1);
    SEPPIA_TEST_CHECK(id_sup.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);

    const auto big = make_blob(400, 4);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({9, 9}), big, *id1).has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id_sup) != nullptr);

    test::TempDir tmp2("disk_prot_warm");
    auto store2 = disk::open(tmp2.path(), 512, make_fp());
    auto warm = make_entry({10, 20});
    warm.warmed_prefix = true;
    const auto w_id = store2->park_bytes(warm, make_blob(150, 5));
    const auto p_id = store2->park_bytes(make_entry({30, 40}), make_blob(150, 6));
    const auto o_id = store2->park_bytes(make_entry({50, 60}), make_blob(150, 7));
    SEPPIA_TEST_CHECK(w_id.has_value() && p_id.has_value() && o_id.has_value());

    SEPPIA_TEST_CHECK(
        !store2->park_bytes(make_entry({70, 80}), make_blob(250, 8), *p_id).has_value());
    SEPPIA_TEST_CHECK(store2->meta(*w_id) != nullptr);
    SEPPIA_TEST_CHECK(store2->meta(*p_id) != nullptr);
    SEPPIA_TEST_CHECK(store2->meta(*o_id) != nullptr);
}

void test_tenant_ns_isolation_and_v3_persistence() {
    test::TempDir tmp("disk_tenant_ns");
    const auto fp = make_fp();
    const auto b1 = make_blob(128, 11);
    const auto b2 = make_blob(128, 22);
    {
        auto store = disk::open(tmp.path(), 1024, fp);
        Entry e1 = make_entry({1, 2, 3, 4});
        e1.tenant_ns = 1001;
        Entry e2 = make_entry({1, 2, 3, 4});
        e2.tenant_ns = 2002;
        const auto id1 = store->park_bytes(e1, b1);
        const auto id2 = store->park_bytes(e2, b2);
        SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value() && *id1 != *id2);
        SEPPIA_TEST_CHECK(!store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 0).has_value());
        const auto m1 = store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 1001);
        const auto m2 = store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 2002);
        SEPPIA_TEST_CHECK(m1.has_value() && m1->id == *id1);
        SEPPIA_TEST_CHECK(m2.has_value() && m2->id == *id2);
    }
    {
        auto reopened = disk::open(tmp.path(), 1024, fp);
        const auto m1 = reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 1001);
        const auto m2 = reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 2002);
        SEPPIA_TEST_CHECK(m1.has_value() && m2.has_value());
        SEPPIA_TEST_CHECK(!reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 9999).has_value());
        expect_blob(*reopened, m1->id, b1);
        expect_blob(*reopened, m2->id, b2);
    }
}

void test_direct_io_large_blob_image_isolation_and_dir_lock() {
    test::TempDir tmp("disk_direct_io_lock");
    const auto fp = make_fp(0x55AA123456789ABFULL);

    const auto big_a = make_blob((std::size_t{192} << 10) + 137u, 13);
    const auto big_b = make_blob((std::size_t{192} << 10) + 137u, 91);

    ImageDigest img_a{1, 2, {0x1111ULL, 0x2222ULL, 0x3333ULL, 0x4444ULL}};
    ImageDigest img_b{1, 2, {0xAAAAULL, 0xBBBBULL, 0xCCCCULL, 0xDDDDULL}};

    {
        auto lk1 = os::DirLock::try_lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(lk1.has_value() && lk1->is_locked());
        auto lk2 = os::DirLock::try_lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(!lk2.has_value());
        lk1->unlock();
        SEPPIA_TEST_CHECK(!lk1->is_locked());
    }

    {
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        Entry e_a = make_entry({10, 20, 30, 40});
        e_a.tenant_ns = 77;
        e_a.image_digests = {img_a};
        Entry e_b = make_entry({10, 20, 30, 40});
        e_b.tenant_ns = 77;
        e_b.image_digests = {img_b};

        const auto id_a = store->park_bytes(e_a, big_a);
        const auto id_b = store->park_bytes(e_b, big_b);
        SEPPIA_TEST_CHECK(id_a.has_value() && id_b.has_value() && *id_a != *id_b);

        const auto entries = store->list_entries();
        SEPPIA_TEST_EQ(entries.size(), std::size_t{2});
        SEPPIA_TEST_EQ(store->flush_to_disk(), std::size_t{2});
    }

    {
        auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->list_entries().size(), std::size_t{2});

        const std::vector<int32_t> q{10, 20, 30, 40, 50};
        const std::array<ImageDigest, 1> qa{img_a};
        const std::array<ImageDigest, 1> qb{img_b};
        SEPPIA_TEST_CHECK(!reopened->find_prefix(q, 2, 77).has_value());
        const auto ha = reopened->find_prefix(q, 2, 77, qa);
        const auto hb = reopened->find_prefix(q, 2, 77, qb);
        SEPPIA_TEST_CHECK(ha.has_value() && hb.has_value() && ha->id != hb->id);
        expect_blob(*reopened, ha->id, big_a);
        expect_blob(*reopened, hb->id, big_b);
    }
}

void test_adversarial_corruption_fingerprints_and_readonly_dir() {
    const Fingerprint fp = make_fp(0xABCDEF0123456789ULL);
    const auto good_blob = make_blob(256, 33);
    const auto victim_blob = make_blob(256, 77);
    const auto direct_blob = make_blob((std::size_t{96} << 10) + 73u, 51);

    auto read_raw = [](const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_raw = [](const std::filesystem::path& p, std::string_view data) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    };

    test::TempDir tmp("disk_adversarial");
    std::filesystem::path victim_path;
    {
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        const auto good_id = store->park_bytes(make_entry({10, 20, 30, 40}), good_blob);
        const auto victim_id = store->park_bytes(make_entry({50, 60, 70, 80}), victim_blob);
        SEPPIA_TEST_CHECK(good_id.has_value() && victim_id.has_value());
        for (const auto& it : std::filesystem::directory_iterator(tmp.path())) {
            if (!it.is_regular_file() || it.path().extension() != ".kv") continue;
            const std::string bytes = read_raw(it.path());
            if (bytes.size() >= victim_blob.size() &&
                std::memcmp(bytes.data() + bytes.size() - victim_blob.size(), victim_blob.data(),
                            victim_blob.size()) == 0) {
                victim_path = it.path();
                break;
            }
        }
    }
    SEPPIA_TEST_CHECK(!victim_path.empty());
    const std::string valid_raw = read_raw(victim_path);

    auto assert_corrupt_unlinked = [&](std::string mutated) {
        write_raw(victim_path, mutated);
        auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(victim_path));
        const auto good_hit = reopened->find_prefix(std::vector<int32_t>{10, 20, 30, 40, 50}, 2);
        SEPPIA_TEST_CHECK(good_hit.has_value());
        expect_blob(*reopened, good_hit->id, good_blob);
    };

    {
        std::string bad_magic = valid_raw;
        bad_magic[3] = 'X';
        assert_corrupt_unlinked(std::move(bad_magic));
    }
    {
        std::string bad_ver = valid_raw;
        bad_ver[4] = static_cast<char>(bad_ver[4] + 1);
        assert_corrupt_unlinked(std::move(bad_ver));
    }
    {
        assert_corrupt_unlinked(valid_raw.substr(0, 64));
        assert_corrupt_unlinked("");
    }
    {
        assert_corrupt_unlinked(valid_raw.substr(0, valid_raw.size() - victim_blob.size()));
    }
    {
        std::string bad_kv_enum = valid_raw;
        bad_kv_enum[41] = 0x01;
        assert_corrupt_unlinked(std::move(bad_kv_enum));
    }
    {
        std::string bad_rec_enum = valid_raw;
        bad_rec_enum[53] = 0x01;
        assert_corrupt_unlinked(std::move(bad_rec_enum));
    }
    {
        std::string bad_token = valid_raw;
        bad_token[112] ^= 0x01;
        assert_corrupt_unlinked(std::move(bad_token));
    }
    {
        std::string bad_tenant = valid_raw;
        bad_tenant[104] ^= 0x01;
        assert_corrupt_unlinked(std::move(bad_tenant));
    }

    {
        std::vector<Fingerprint> mismatched;
        for (int field = 0; field < 8; ++field) {
            Fingerprint other = fp;
            if (field == 0) other.model_hash ^= 1ULL;
            else if (field == 1) other.policy_hash ^= 1ULL;
            else if (field == 2) other.edit_hash ^= 1ULL;
            else if (field == 3) other.drafter_hash ^= 1ULL;
            else if (field == 4) other.kv_format = kv::Format::fp8;
            else if (field == 5) other.layout_version += 1;
            else if (field == 6) other.kv_page_tokens = 32;
            else other.recurrent_state_dtype = RecurrentStateDtype::bf16;
            mismatched.push_back(other);
        }
        for (const Fingerprint& other : mismatched) {
            auto s = disk::open(tmp.path(), std::size_t{4} << 20, other);
            SEPPIA_TEST_EQ(s->stats().disk->slots_used, 0);
        }
        auto orig = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(orig->stats().disk->slots_used, 1);
    }

    {
        test::TempDir live_tmp("disk_post_open_corrupt");
        auto store = disk::open(live_tmp.path(), std::size_t{4} << 20, fp);
        const auto small_id = store->park_bytes(make_entry({1, 2, 3}), good_blob);
        const auto big_id = store->park_bytes(make_entry({4, 5, 6}), direct_blob);
        SEPPIA_TEST_CHECK(small_id.has_value() && big_id.has_value());

        for (const auto& it : std::filesystem::directory_iterator(live_tmp.path())) {
            if (!it.is_regular_file() || it.path().extension() != ".kv") continue;
            if (std::filesystem::file_size(it.path()) > 4096) {
                std::filesystem::resize_file(it.path(), 120);
            } else {
                std::filesystem::remove(it.path());
            }
        }
        std::vector<std::byte> small_out(good_blob.size());
        std::vector<std::byte> big_out(direct_blob.size());
        SEPPIA_TEST_CHECK(!store->restore_bytes(*small_id, small_out));
        SEPPIA_TEST_CHECK(!store->restore_bytes(*big_id, big_out));
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{0});
    }

    if (!os::k_is_windows) {
        test::TempDir ro_tmp("disk_readonly");
        {
            auto store = disk::open(ro_tmp.path(), std::size_t{4} << 20, fp);
            SEPPIA_TEST_CHECK(store->park_bytes(make_entry({10, 20, 30}), good_blob).has_value());
            write_raw(ro_tmp.child("corrupt.kv"), "BAD!");
        }
        namespace fs = std::filesystem;
        struct PermRestore {
            fs::path dir;
            ~PermRestore() noexcept {
                std::error_code ec;
                fs::permissions(dir, fs::perms::owner_all, fs::perm_options::add, ec);
            }
        } guard{ro_tmp.path()};

        std::error_code ec;
        fs::permissions(ro_tmp.path(),
                        fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write,
                        fs::perm_options::remove, ec);
        std::FILE* probe_fp = os::open_file_write(ro_tmp.child("write_probe"));
        if (probe_fp != nullptr) {
            std::fclose(probe_fp);
            fs::remove(ro_tmp.child("write_probe"), ec);
        } else {
            auto ro_store = disk::open(ro_tmp.path(), std::size_t{4} << 20, fp);
            SEPPIA_TEST_EQ(ro_store->stats().disk->slots_used, 1);
            const auto hit = ro_store->find_prefix(std::vector<int32_t>{10, 20, 30, 40}, 2);
            SEPPIA_TEST_CHECK(hit.has_value());
            expect_blob(*ro_store, hit->id, good_blob);
            SEPPIA_TEST_CHECK(!ro_store->park_bytes(make_entry({90, 91, 92}), good_blob).has_value());
            SEPPIA_TEST_EQ(ro_store->stats().disk->slots_used, 1);
        }
    }
}

void test_budget_churn_and_longest_prefix() {
    test::TempDir tmp("disk_churn_prefix");
    const Fingerprint fp = make_fp(0x42424242ULL);
    constexpr std::size_t k_budget_bytes = 2048;
    auto store = disk::open(tmp.path(), k_budget_bytes, fp);

    for (int i = 0; i < 32; ++i) {
        const std::size_t sz = 256u + static_cast<std::size_t>((i % 3) * 192u);
        const auto blob = make_blob(sz, static_cast<uint8_t>(i + 1));
        const auto id = store->park_bytes(make_entry({100 + i, 200 + i, 300 + i}), blob);
        SEPPIA_TEST_CHECK(id.has_value());
        SEPPIA_TEST_CHECK(store->stats().disk->used_bytes <= k_budget_bytes);
        expect_blob(*store, *id, blob);
    }

    const auto before_huge = store->stats().disk.value();
    SEPPIA_TEST_CHECK(
        !store->park_bytes(make_entry({999, 998}), make_blob(k_budget_bytes + 1, 7)).has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, before_huge.slots_used);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, before_huge.used_bytes);

    store->clear();
    const auto b4 = make_blob(200, 1);
    const auto b8 = make_blob(200, 2);
    const auto b12 = make_blob(200, 3);
    auto e4 = make_entry({1, 2, 3, 4});
    e4.warmed_prefix = true;
    auto e8 = make_entry({1, 2, 3, 4, 5, 6, 7, 8});
    e8.warmed_prefix = true;
    const auto id4 = store->park_bytes(e4, b4);
    const auto id8 = store->park_bytes(e8, b8);
    const auto id12 = store->park_bytes(make_entry({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}), b12);
    SEPPIA_TEST_CHECK(id4.has_value() && id8.has_value() && id12.has_value());

    const auto hit12 = store->find_prefix(
        std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99}, 2);
    SEPPIA_TEST_CHECK(hit12.has_value() && hit12->id == *id12 && hit12->matched_tokens == 12);

    const auto hit8 =
        store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 999}, 2);
    SEPPIA_TEST_CHECK(hit8.has_value() && hit8->id == *id8 && hit8->matched_tokens == 8);

    const auto hit4 = store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 999}, 2);
    SEPPIA_TEST_CHECK(hit4.has_value() && hit4->id == *id4 && hit4->matched_tokens == 4);
}

void test_single_byte_payload_corruption_rejected() {
    test::TempDir tmp("disk_payload_bitflip");
    const Fingerprint fp = make_fp(0x51525354ULL);
    const auto blob = make_blob(4096, 19);
    {
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_CHECK(store->park_bytes(make_entry({10, 20, 30, 40}), blob).has_value());
    }

    std::filesystem::path kv_file;
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") {
            kv_file = entry.path();
            break;
        }
    }
    SEPPIA_TEST_CHECK(!kv_file.empty());
    auto raw = os::read_file(kv_file);
    SEPPIA_TEST_CHECK(raw.size() > blob.size());
    raw.back() ^= std::byte{0x01};
    {
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp);
    const auto hit = reopened->find_prefix(std::vector<int32_t>{10, 20, 30, 40}, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    std::vector<std::byte> got(blob.size());
    SEPPIA_TEST_CHECK(!reopened->restore_bytes(hit->id, got));
}

void test_meta_checksum_and_stale_v4_self_heal() {
    test::TempDir tmp("disk_v5_meta_and_v4");
    const Fingerprint fp = make_fp(0x61626364ULL);
    const auto blob = make_blob(4096, 33);
    {
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_CHECK(store->park_bytes(make_entry({11, 22, 33, 44}), blob).has_value());
    }
    std::filesystem::path kv_file;
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") kv_file = entry.path();
    }
    SEPPIA_TEST_CHECK(!kv_file.empty());

    auto raw = os::read_file(kv_file);
    raw[104] ^= std::byte{0x01};
    {
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    {
        auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 0);
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
    }

    const std::filesystem::path stale_v4 = tmp.child("stale_v4.kv");
    {
        std::vector<std::byte> v4(112 + 16, std::byte{0});
        std::memcpy(v4.data(), "SPKV", 4);
        const uint32_t ver4 = 4;
        std::memcpy(v4.data() + 4, &ver4, sizeof(ver4));
        std::ofstream out(stale_v4, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(v4.data()), static_cast<std::streamsize>(v4.size()));
    }
    auto healed = disk::open(tmp.path(), std::size_t{4} << 20, fp);
    SEPPIA_TEST_EQ(healed->stats().disk->slots_used, 0);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(stale_v4));
}

void test_seam4_enospc_atomic_direct_and_buffered_and_tsan() {
    auto count_tmp = [](const std::filesystem::path& dir) {
        std::size_t n = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            if (os::path_utf8(e.path().filename()).find(".tmp.") != std::string::npos) ++n;
        }
        return n;
    };

    for (const std::size_t blob_bytes : {std::size_t{4096}, std::size_t{128} << 10}) {
        test::TempDir tmp(blob_bytes < 65536 ? "disk_enospc_buf" : "disk_enospc_direct");
        const Fingerprint fp = make_fp(0x77889900ULL + blob_bytes);
        const auto b1 = make_blob(blob_bytes, 11);
        const auto b2 = make_blob(blob_bytes, 22);
        const auto b3 = make_blob(blob_bytes, 33);
        const std::size_t budget = blob_bytes * 2;
        {
            auto seed = disk::open(tmp.path(), budget, fp);
            SEPPIA_TEST_CHECK(seed->park_bytes(make_entry({1, 2, 3}), b1).has_value());
            SEPPIA_TEST_CHECK(seed->park_bytes(make_entry({4, 5, 6}), b2).has_value());
            SEPPIA_TEST_EQ(seed->stats().disk->slots_used, 2);
        }

        auto faulty = disk::open(tmp.path(), budget, fp);
        SEPPIA_TEST_EQ(faulty->stats().disk->slots_used, 2);
        {
            fault::Scope inject(
                fault::Rule{.point = fault::Point::disk_enospc, .byte_limit = blob_bytes / 2});
            SEPPIA_TEST_CHECK(!faulty->park_bytes(make_entry({7, 8, 9}), b3).has_value());
        }
        SEPPIA_TEST_EQ(count_tmp(tmp.path()), std::size_t{0});
        SEPPIA_TEST_EQ(faulty->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(faulty->stats().disk->used_bytes, budget);

        const auto h1 = faulty->find_prefix(std::vector<int32_t>{1, 2, 3}, 1);
        const auto h2 = faulty->find_prefix(std::vector<int32_t>{4, 5, 6}, 1);
        SEPPIA_TEST_CHECK(h1.has_value() && h2.has_value());
        expect_blob(*faulty, h1->id, b1);
        expect_blob(*faulty, h2->id, b2);
    }

    {
        test::TempDir tmp("disk_tsan_enospc");
        const Fingerprint fp = make_fp(0x8899AABBULL);
        const auto seed_blob = make_blob(2048, 5);
        const auto big_blob = make_blob(8192, 9);
        auto store = disk::open(tmp.path(), std::size_t{64} << 10, fp);
        const auto id0 = store->park_bytes(make_entry({100, 101, 102}), seed_blob);
        SEPPIA_TEST_CHECK(id0.has_value());
        fault::Scope inject(fault::Rule{.point = fault::Point::disk_enospc, .byte_limit = 4096});

        constexpr int k_threads = 8;
        std::barrier gate(k_threads);
        std::atomic<int> errs{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&, t] {
                try {
                    gate.arrive_and_wait();
                    std::vector<std::byte> out(seed_blob.size());
                    for (int i = 0; i < 40; ++i) {
                        if ((t & 1) == 0) {
                            if (store->park_bytes(make_entry({200 + t, i}), big_blob).has_value()) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else {
                            const auto hit = store->find_prefix(std::vector<int32_t>{100, 101, 102}, 1);
                            if (!hit.has_value() || !store->restore_bytes(hit->id, out) ||
                                out != seed_blob) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } catch (...) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(count_tmp(tmp.path()), std::size_t{0});
    }
}

void test_layout_v5_rejects_stale_v4_and_preserves_shallow_prefix() {
    test::TempDir tmp("tier_disk_v5_and_prefix");
    const Fingerprint fp_default{};
    SEPPIA_TEST_EQ(fp_default.layout_version, uint32_t{5});

    Fingerprint fp_v4 = fp_default;
    fp_v4.model_hash = 0x55AA112233445566ULL;
    fp_v4.policy_hash = 0x665544332211AA55ULL;
    fp_v4.layout_version = 4;

    const auto blob_a = make_blob(256, 31);
    {
        auto old_store = disk::open(tmp.path(), 4096, fp_v4);
        SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({1, 2, 3, 4}), blob_a).has_value());
    }

    Fingerprint fp_v5 = fp_v4;
    fp_v5.layout_version = fp_default.layout_version;
    {
        auto new_store = disk::open(tmp.path(), 4096, fp_v5);
        SEPPIA_TEST_EQ(new_store->stats().disk->slots_used, 0);

        const auto id_short = new_store->park_bytes(make_entry({10, 20, 30}), make_blob(200, 1));
        SEPPIA_TEST_CHECK(id_short.has_value());
        const auto id_long =
            new_store->park_bytes(make_entry({10, 20, 30, 40, 50}), make_blob(200, 2));
        SEPPIA_TEST_CHECK(id_long.has_value());
        SEPPIA_TEST_CHECK(new_store->meta(*id_short) != nullptr);
        SEPPIA_TEST_CHECK(new_store->meta(*id_long) != nullptr);
        SEPPIA_TEST_EQ(new_store->stats().disk->slots_used, 2);

        const auto id_exact = new_store->park_bytes(make_entry({10, 20, 30}), make_blob(200, 3));
        SEPPIA_TEST_CHECK(id_exact.has_value());
        SEPPIA_TEST_CHECK(new_store->meta(*id_short) == nullptr);
        SEPPIA_TEST_CHECK(new_store->meta(*id_exact) != nullptr);
        SEPPIA_TEST_CHECK(new_store->meta(*id_long) != nullptr);
        SEPPIA_TEST_EQ(new_store->stats().disk->slots_used, 2);
    }
}

void test_wave_r2_multi_fingerprint_dir_budget_and_multiprocess_reinspect() {
    {
        test::TempDir tmp("disk_multi_fp");
        Fingerprint fp_a = make_fp(0xABCD0001ULL);
        fp_a.kv_format = kv::Format::fp8;
        fp_a.kv_page_tokens = 16;
        fp_a.recurrent_state_dtype = RecurrentStateDtype::fp32;

        Fingerprint fp_b = fp_a;
        fp_b.kv_format = kv::Format::seal2;

        Fingerprint fp_c = fp_a;
        fp_c.kv_page_tokens = 32;

        Fingerprint fp_d = fp_a;
        fp_d.recurrent_state_dtype = RecurrentStateDtype::bf16;

        auto sa = disk::open(tmp.path(), std::size_t{4} << 20, fp_a);
        auto sb = disk::open(tmp.path(), std::size_t{4} << 20, fp_b);
        auto sc = disk::open(tmp.path(), std::size_t{4} << 20, fp_c);
        auto sd = disk::open(tmp.path(), std::size_t{4} << 20, fp_d);

        const auto e = make_entry({10, 20, 30, 40});
        const auto ba = make_blob(256, 1);
        const auto bb = make_blob(256, 2);
        const auto bc = make_blob(256, 3);
        const auto bd = make_blob(256, 4);

        const auto ida = sa->park_bytes(e, ba);
        const auto idb = sb->park_bytes(e, bb);
        const auto idc = sc->park_bytes(e, bc);
        const auto idd = sd->park_bytes(e, bd);
        SEPPIA_TEST_CHECK(ida.has_value() && idb.has_value() && idc.has_value() && idd.has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{4});
        expect_blob(*sa, *ida, ba);
        expect_blob(*sb, *idb, bb);
        expect_blob(*sc, *idc, bc);
        expect_blob(*sd, *idd, bd);
    }

    {
        test::TempDir tmp("disk_dir_wide_budget");
        Fingerprint fp_a = make_fp(0x11110001ULL);
        Fingerprint fp_b = make_fp(0x22220002ULL);
        const auto blob = make_blob(512, 7);

        auto sa = disk::open(tmp.path(), 1024, fp_a);
        SEPPIA_TEST_CHECK(sa->park_bytes(make_entry({1, 2, 3}), blob).has_value());
        SEPPIA_TEST_CHECK(sa->park_bytes(make_entry({4, 5, 6}), blob).has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

        auto sb = disk::open(tmp.path(), 1024, fp_b);
        SEPPIA_TEST_CHECK(sb->park_bytes(make_entry({7, 8, 9}), blob).has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
        SEPPIA_TEST_CHECK(sb->park_bytes(make_entry({10, 11, 12}), blob).has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
    }

    {
        test::TempDir tmp("disk_mp_reinspect");
        const auto fp = make_fp(0x33330003ULL);
        const auto entry = make_entry({50, 60, 70});
        const auto blob_v1 = make_blob(256, 10);
        const auto blob_v2 = make_blob(256, 99);

        auto proc1 = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        const auto id1 = proc1->park_bytes(entry, blob_v1);
        SEPPIA_TEST_CHECK(id1.has_value());

        auto proc2 = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        const auto id2 = proc2->park_bytes(entry, blob_v2);
        SEPPIA_TEST_CHECK(id2.has_value());

        std::vector<std::byte> out(blob_v1.size());
        SEPPIA_TEST_CHECK(proc1->restore_bytes(*id1, out));
        SEPPIA_TEST_CHECK(out == blob_v2);
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

        const auto blob_v3 = make_blob(512, 77);
        SEPPIA_TEST_CHECK(proc2->park_bytes(entry, blob_v3).has_value());
        SEPPIA_TEST_CHECK(!proc1->restore_bytes(*id1, out));
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
        const auto hit_v3 = proc2->find_prefix(entry.tokens, 1);
        SEPPIA_TEST_CHECK(hit_v3.has_value());
        expect_blob(*proc2, hit_v3->id, blob_v3);
    }
}

void test_chunked_restore_replaced_source() {
    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "512");
    constexpr std::size_t k_bytes = (std::size_t{16} << 20) + 1;
    const auto old_bytes = make_blob(k_bytes, 17);
    const auto new_bytes = make_blob(k_bytes, 23);
    for (const bool is_external : {false, true}) {
        for (const auto& [after_chunk, metadata_only] :
             {std::pair{1, false}, {2, false}, {1, true}, {2, true}}) {
            test::TempDir tmp("disk_source_epoch");
            auto reader = disk::open(tmp.path(), 2 * k_bytes, make_fp());
            auto entry = make_entry({11, 12, 13}, {21});
            entry.runtime_metadata = {4};
            const auto& expected = metadata_only ? old_bytes : new_bytes;
            const auto prior = reader->park_bytes(entry, old_bytes).value();
            auto writer = is_external ? disk::open(tmp.path(), 2 * k_bytes, make_fp()) : nullptr;
            auto& target = writer ? *writer : *reader;
            uint64_t replacement = 0;
            int chunks = 0;
            const bool restored = reader->restore_chunked(
                prior, k_bytes,
                [&](std::size_t, std::size_t, const std::byte*, bool, Stream) {
                    if (++chunks == after_chunk) {
                        if (metadata_only) entry.runtime_metadata = {5};
                        replacement = target.park_bytes(entry, expected).value();
                    }
                    return true;
                },
                Stream{});
            SEPPIA_TEST_CHECK(chunks >= after_chunk);
            SEPPIA_TEST_CHECK(!restored);
            SEPPIA_TEST_CHECK(target.meta(replacement)->entry.runtime_metadata ==
                               entry.runtime_metadata);
            std::vector<std::byte> bytes(k_bytes);
            SEPPIA_TEST_CHECK(target.restore_bytes(replacement, bytes));
            SEPPIA_TEST_CHECK(bytes == expected);
            const auto hit = reader->find_prefix(entry.tokens, 1);
            SEPPIA_TEST_CHECK(hit.has_value());
            SEPPIA_TEST_CHECK(reader->meta(hit->id)->entry.runtime_metadata == entry.runtime_metadata);
            std::fill(bytes.begin(), bytes.end(), std::byte{0});
            SEPPIA_TEST_CHECK(reader->restore_chunked(
                hit->id, k_bytes,
                [&](std::size_t off, std::size_t len, const std::byte* ptr, bool, Stream) {
                    std::memcpy(bytes.data() + off, ptr, len);
                    return true;
                },
                Stream{}));
            SEPPIA_TEST_CHECK(bytes == expected);
        }
    }
}

void test_wave_r4_chunked_restore_cancel_and_eof_checksum_rollback() {
    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "512");
    test::TempDir tmp("disk_chunked_restore_r4");
    const auto fp = make_fp(0x44440004ULL);
    auto store = disk::open(tmp.path(), std::size_t{64} << 20, fp);

    constexpr std::size_t k_blob_bytes = (std::size_t{18} << 20) + 1234u;
    const auto entry = make_entry({101, 102, 103, 104});
    std::vector<std::byte> payload(k_blob_bytes);
    for (std::size_t i = 0; i < k_blob_bytes; ++i) {
        payload[i] = static_cast<std::byte>((i * 31u + 7u) & 0xFFu);
    }
    const auto id = store->park_bytes(entry, payload);
    SEPPIA_TEST_CHECK(id.has_value());

    std::vector<std::byte> restored(k_blob_bytes);
    int chunk_count = 0;
    std::size_t max_chunk = 0;
    const bool ok_full = store->restore_chunked(
        *id, k_blob_bytes,
        [&](std::size_t offset, std::size_t len, const std::byte* data, bool, Stream) -> bool {
            ++chunk_count;
            max_chunk = std::max(max_chunk, len);
            std::memcpy(restored.data() + offset, data, len);
            return true;
        },
        Stream{}, CancelToken{});
    SEPPIA_TEST_CHECK(ok_full);
    SEPPIA_TEST_CHECK(chunk_count >= 2);
    SEPPIA_TEST_CHECK(max_chunk <= (std::size_t{16} << 20));
    SEPPIA_TEST_CHECK(restored == payload);

    std::atomic<uint8_t> cancel_flag{0};
    int cancel_chunks = 0;
    const bool ok_cancelled = store->restore_chunked(
        *id, k_blob_bytes,
        [&](std::size_t, std::size_t, const std::byte*, bool, Stream) -> bool {
            ++cancel_chunks;
            cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                              std::memory_order_release);
            return true;
        },
        Stream{}, CancelToken{&cancel_flag});
    SEPPIA_TEST_CHECK(!ok_cancelled);
    SEPPIA_TEST_EQ(cancel_chunks, 1);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    std::vector<std::byte> restored_after_cancel(k_blob_bytes);
    SEPPIA_TEST_CHECK(store->restore_chunked(
        *id, k_blob_bytes,
        [&](std::size_t offset, std::size_t len, const std::byte* data, bool, Stream) -> bool {
            std::memcpy(restored_after_cancel.data() + offset, data, len);
            return true;
        },
        Stream{}, CancelToken{}));
    SEPPIA_TEST_CHECK(restored_after_cancel == payload);

    bool propagated_device_error = false;
    try {
        (void)store->restore_chunked(
            *id, k_blob_bytes,
            [](std::size_t, std::size_t, const std::byte*, bool, Stream) -> bool {
                throw DeviceError(700, true, "injected fatal device error");
            },
            Stream{}, CancelToken{});
    } catch (const DeviceError& e) {
        propagated_device_error = e.is_fatal() && e.code() == 700;
    }
    SEPPIA_TEST_CHECK(propagated_device_error);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    std::filesystem::path kv_path;
    for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
        if (de.path().extension() == ".kv") {
            kv_path = de.path();
            break;
        }
    }
    SEPPIA_TEST_CHECK(!kv_path.empty());
    const auto hidden = tmp.child("away");
    const auto saved = store->meta(*id);
    std::filesystem::rename(kv_path, hidden);
    const auto accept = [](std::size_t, std::size_t, const std::byte*, bool, Stream) { return true; };
    SEPPIA_TEST_CHECK(!store->restore_chunked(*id, k_blob_bytes, accept, Stream{}));
    SEPPIA_TEST_CHECK(store->meta(*id) == saved);
    std::filesystem::rename(hidden, kv_path);
    SEPPIA_TEST_CHECK(store->restore_chunked(*id, k_blob_bytes, accept, Stream{}));
    {
        std::fstream f(kv_path, std::ios::in | std::ios::out | std::ios::binary);
        SEPPIA_TEST_CHECK(f.good());
        f.seekg(-128, std::ios::end);
        char b = 0;
        f.read(&b, 1);
        b = static_cast<char>(b ^ 0x5A);
        f.seekp(-128, std::ios::end);
        f.write(&b, 1);
        f.flush();
    }

    const bool ok_corrupt = store->restore_chunked(
        *id, k_blob_bytes,
        [](std::size_t, std::size_t, const std::byte*, bool, Stream) -> bool { return true; },
        Stream{}, CancelToken{});
    SEPPIA_TEST_CHECK(!ok_corrupt);
    SEPPIA_TEST_CHECK(!store->meta(*id));
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
}

void test_issue544_stale_namespace_startup_sweep_and_user_file_safety() {
    {
        test::TempDir tmp("disk_issue544_legacy_sweep");
        const Fingerprint fp_old = make_fp(0x81dc000011223344ULL);
        const Fingerprint fp_active = make_fp(0x3b85000055667788ULL);
        const auto old_blob = make_blob(512, 11);
        const auto active_blob = make_blob(512, 22);

        {
            auto active_seed = disk::open(tmp.path(), std::size_t{4} << 20, fp_active);
            SEPPIA_TEST_CHECK(
                active_seed->park_bytes(make_entry({10, 20, 30}), active_blob).has_value());
        }
        std::filesystem::path active_kv;
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (de.is_regular_file() && de.path().extension() == ".kv") active_kv = de.path();
        }
        SEPPIA_TEST_CHECK(!active_kv.empty());

        std::filesystem::path old_kv;
        std::filesystem::path old_warm_kv;
        std::filesystem::path trunc_foreign;
        {
            auto old_store = disk::open(tmp.path(), std::size_t{4} << 20, fp_old);
            SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({1, 2, 3}), old_blob).has_value());
            SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({7, 8, 9}), old_blob).has_value());
            Entry warm = make_entry({4, 5, 6});
            warm.warmed_prefix = true;
            SEPPIA_TEST_CHECK(old_store->park_bytes(warm, old_blob).has_value());
        }
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (!de.is_regular_file() || de.path().extension() != ".kv" || de.path() == active_kv) {
                continue;
            }
            const std::string name = os::path_utf8(de.path().filename());
            if (name.ends_with(".warm.kv")) old_warm_kv = de.path();
            else if (old_kv.empty()) old_kv = de.path();
            else trunc_foreign = de.path();
        }
        SEPPIA_TEST_CHECK(!old_kv.empty() && !old_warm_kv.empty() && !trunc_foreign.empty());

        const std::filesystem::path legacy_kv =
            tmp.child(os::hex_u64(fp_old.model_hash) + "_1122334455667788.kv");
        const std::filesystem::path legacy_warm_kv =
            tmp.child(os::hex_u64(fp_old.model_hash) + "_8877665544332211.warm.kv");
        std::filesystem::rename(old_kv, legacy_kv);
        std::filesystem::rename(old_warm_kv, legacy_warm_kv);
        std::filesystem::resize_file(trunc_foreign, 200);

        const std::filesystem::path user_notes = tmp.child("notes.txt");
        const std::filesystem::path user_kv = tmp.child("user_data.kv");
        const std::filesystem::path user_tmp = tmp.child("keep.tmp.txt");
        test::write_text_file(user_notes, "keep me");
        test::write_text_file(user_kv, "custom key=value data");
        test::write_text_file(user_tmp, "not a seppia kv temp");

        SEPPIA_TEST_CHECK(std::filesystem::exists(legacy_kv));
        SEPPIA_TEST_CHECK(std::filesystem::exists(legacy_warm_kv));
        SEPPIA_TEST_CHECK(std::filesystem::exists(trunc_foreign));

        auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp_active);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(legacy_kv));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(legacy_warm_kv));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(trunc_foreign));

        SEPPIA_TEST_CHECK(std::filesystem::exists(user_notes));
        SEPPIA_TEST_CHECK(std::filesystem::exists(user_kv));
        SEPPIA_TEST_CHECK(std::filesystem::exists(user_tmp));

        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, active_blob.size());
        const auto hit = reopened->find_prefix(std::vector<int32_t>{10, 20, 30, 40}, 2);
        SEPPIA_TEST_CHECK(hit.has_value());
        expect_blob(*reopened, hit->id, active_blob);
    }

    {
        test::TempDir tmp("disk_issue544_foreign_warm_evict");
        const Fingerprint fp_old = make_fp(0x1111aaaaULL);
        const Fingerprint fp_new = make_fp(0x2222bbbbULL);
        const auto blob = make_blob(768, 5);

        {
            auto old_store = disk::open(tmp.path(), 1024, fp_old);
            Entry warm = make_entry({1, 2, 3});
            warm.warmed_prefix = true;
            SEPPIA_TEST_CHECK(old_store->park_bytes(warm, blob).has_value());
        }

        auto new_store = disk::open(tmp.path(), 1024, fp_new);
        const auto id = new_store->park_bytes(make_entry({4, 5, 6}), blob);
        SEPPIA_TEST_CHECK(id.has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
        expect_blob(*new_store, *id, blob);
    }

    {
        test::TempDir tmp("disk_issue544_over_budget_startup_sweep");
        const Fingerprint fp_old = make_fp(0x3333ccccULL);
        const Fingerprint fp_new = make_fp(0x4444ddddULL);
        const auto blob = make_blob(512, 9);

        {
            auto old_store = disk::open(tmp.path(), 2048, fp_old);
            SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({1, 2}), blob).has_value());
            SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({3, 4}), blob).has_value());
            SEPPIA_TEST_CHECK(old_store->park_bytes(make_entry({5, 6}), blob).has_value());
            SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{3});
        }

        auto new_store = disk::open(tmp.path(), 1024, fp_new);
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
        SEPPIA_TEST_EQ(new_store->stats().disk->slots_used, 0);
    }
}

void test_unremovable_zombie_eviction_no_loop_and_symlink_safety() {
    test::TempDir tmp("disk_zombie_no_loop");
    const auto fp = make_fp(0x7777aaaaULL);
    const auto blob = make_blob(128, 3);
    auto store = disk::open(tmp.path(), 2 * blob.size(), fp);

    const auto id_a = store->park_bytes(make_entry({10, 20}), blob);
    SEPPIA_TEST_CHECK(id_a.has_value());
    const auto path_a = first_kv_file(tmp.path());

    const auto id_b = store->park_bytes(make_entry({30, 40}), blob);
    SEPPIA_TEST_CHECK(id_b.has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());

    std::filesystem::remove(path_a);
    std::filesystem::create_directory(path_a);
    const auto blocker = path_a / "blocker";
    std::ofstream(blocker).put('x');

    std::vector<std::byte> out(blob.size());
    SEPPIA_TEST_CHECK(!store->restore_bytes(*id_a, out));
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());

    const auto id_c = store->park_bytes(make_entry({50, 60}), blob);
    SEPPIA_TEST_CHECK(id_c.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id_b) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id_c) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    const auto big_blob = make_blob(2 * blob.size(), 9);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({70, 80}), big_blob).has_value());
    SEPPIA_TEST_CHECK(store->meta(*id_c) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());

    store->clear();
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());

    std::filesystem::remove(blocker);
    store->clear();
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{0});
    SEPPIA_TEST_CHECK(!std::filesystem::exists(path_a));

#ifndef _WIN32
    test::TempDir outside("disk_symlink_outside");
    const auto outside_file = outside.child("secret.dat");
    {
        std::ofstream out_stream(outside_file, std::ios::binary);
        out_stream << "do-not-touch";
    }
    const auto planted_link = tmp.path() / "0123456789abcdef_0123456789abcdef.kv";
    std::error_code sym_ec;
    std::filesystem::create_symlink(outside_file, planted_link, sym_ec);
    if (!sym_ec) {
        store.reset();
        auto reopened = disk::open(tmp.path(), 2 * blob.size(), fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 0);
        SEPPIA_TEST_EQ(os::read_text(outside_file), std::string("do-not-touch"));
        std::filesystem::remove(planted_link, sym_ec);
    }
#endif
}

void test_m2_disk_slot_id_concurrent_read_realloc_and_evicted_ids_tsan() {
    test::TempDir tmp("disk_m2_slot_id_tsan");
    const Fingerprint fp = make_fp(0x778899AABBCCDDEEULL);
    auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);

    const auto payload_a = make_blob(64 * 1024, 17);
    const auto id_a = store->park_bytes(make_entry({1, 2, 3, 4}), payload_a);
    SEPPIA_TEST_CHECK(id_a.has_value());

    std::binary_semaphore read_started{0};
    std::binary_semaphore allow_finish{0};
    std::atomic<bool> restore_ok{false};

    std::thread reader([&] {
        std::vector<std::byte> out(payload_a.size());
        bool first_chunk = true;
        const bool ok = store->restore_chunked(
            *id_a, payload_a.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream) {
                std::memcpy(out.data() + off, src, len);
                if (first_chunk) {
                    first_chunk = false;
                    read_started.release();
                    allow_finish.acquire();
                }
                return true;
            },
            nullptr);
        restore_ok.store(ok && out == payload_a, std::memory_order_release);
    });

    read_started.acquire();
    for (int i = 0; i < 48; ++i) {
        const auto blob = make_blob(4096, static_cast<uint8_t>(i + 1));
        SEPPIA_TEST_CHECK(
            store->park_bytes(make_entry({100 + i, 200 + i, 300 + i}), blob).has_value());
    }
    store->remove(*id_a);
    SEPPIA_TEST_CHECK(store->meta(*id_a) == nullptr);
    std::vector<uint64_t> evicted;
    store->drain_evicted_ids(evicted);
    SEPPIA_TEST_CHECK(std::find(evicted.begin(), evicted.end(), *id_a) != evicted.end());
    const std::size_t used_while_reading = store->stats().disk->used_bytes;

    allow_finish.release();
    reader.join();
    SEPPIA_TEST_CHECK(restore_ok.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, used_while_reading);
}

void test_eacces_unlink_path_aliasing_and_budget_cap() {
    {
        test::TempDir tmp("disk_eacces_alias");
        const Fingerprint fp = make_fp(0x91000001ULL);
        const auto b1 = make_blob(256, 0x11);
        const auto b2 = make_blob(256, 0x22);
        const auto b3 = make_blob(256, 0x33);
        auto store = disk::open(tmp.path(), 1024, fp);
        const Entry e1 = make_entry({10, 20, 30});
        const Entry e_other = make_entry({90, 91, 92});

        const auto id1 = store->park_bytes(e1, b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        std::optional<uint64_t> id2;
        {
            fault::Scope inject(fault::Point::disk_eacces_unlink);
            store->remove(*id1);
            SEPPIA_TEST_CHECK(!store->find_prefix(e1.tokens, 1).has_value());
            id2 = store->park_bytes(e1, b2);
            SEPPIA_TEST_CHECK(id2.has_value());
        }
        SEPPIA_TEST_CHECK(store->park_bytes(e_other, b3).has_value());
        std::vector<std::byte> got(b2.size());
        SEPPIA_TEST_CHECK(store->restore_bytes(*id2, got));
        SEPPIA_TEST_CHECK(got == b2);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, b2.size() + b3.size());
    }

    {
        test::TempDir tmp("disk_eacces_inflight_alias");
        const Fingerprint fp = make_fp(0x91000002ULL);
        const auto b1 = make_blob(64 * 1024, 0x41);
        const auto b2 = make_blob(64 * 1024, 0x52);
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        const Entry e1 = make_entry({11, 22, 33, 44});
        const auto id1 = store->park_bytes(e1, b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        std::binary_semaphore read_started{0};
        std::binary_semaphore allow_finish{0};
        std::atomic<bool> reader_ok{false};
        std::thread reader([&] {
            std::vector<std::byte> out(b1.size());
            bool first = true;
            const bool ok = store->restore_chunked(
                *id1, b1.size(),
                [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream) {
                    std::memcpy(out.data() + off, src, len);
                    if (first) {
                        first = false;
                        read_started.release();
                        allow_finish.acquire();
                    }
                    return true;
                },
                nullptr);
            reader_ok.store(ok && out == b1, std::memory_order_release);
        });

        read_started.acquire();
        store->remove(*id1);
        const auto id2 = store->park_bytes(e1, b2);
        SEPPIA_TEST_CHECK(id2.has_value());
        allow_finish.release();
        reader.join();
        SEPPIA_TEST_CHECK(reader_ok.load(std::memory_order_acquire));

        std::vector<std::byte> got2(b2.size());
        SEPPIA_TEST_CHECK(store->restore_bytes(*id2, got2));
        SEPPIA_TEST_CHECK(got2 == b2);
    }

    {
        test::TempDir tmp("disk_eacces_budget_cap");
        const Fingerprint fp = make_fp(0x91000003ULL);
        const auto b1 = make_blob(256, 0x61);
        const auto b2 = make_blob(256, 0x72);
        auto store = disk::open(tmp.path(), 256, fp);

        const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
        SEPPIA_TEST_CHECK(id1.has_value());
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{256});

        {
            fault::Scope inject(fault::Point::disk_eacces_unlink);
            SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({4, 5, 6}), b2).has_value());
            SEPPIA_TEST_CHECK(store->stats().disk->used_bytes <= std::size_t{256});
            for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
                SEPPIA_TEST_CHECK(os::path_utf8(entry.path().filename()).find(".tmp.") ==
                                  std::string::npos);
            }
        }

        const auto id2 = store->park_bytes(make_entry({4, 5, 6}), b2);
        SEPPIA_TEST_CHECK(id2.has_value());
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{256});
        expect_blob(*store, *id2, b2);
    }
}

void test_c3_verify_before_publish_enospc_and_peer_budget() {
    {
        test::TempDir tmp("disk_c3_verify_before_publish");
        const Fingerprint fp = make_fp(0xC3000001ULL);
        const auto blob = make_blob(65536, 0x3A);
        auto store = disk::open(tmp.path(), std::size_t{1} << 20, fp);
        const auto id = store->park_bytes(make_entry({10, 20, 30}), blob);
        SEPPIA_TEST_CHECK(id.has_value());

        for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
            if (entry.path().extension() == ".kv") {
                std::fstream f(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
                f.seekg(-1, std::ios::end);
                char b = 0;
                f.read(&b, 1);
                b ^= 0x55;
                f.seekp(-1, std::ios::end);
                f.write(&b, 1);
                f.flush();
            }
        }

        perf::state().reset();
        int chunk_calls = 0;
        const bool ok = store->restore_chunked(
            *id, blob.size(),
            [&](std::size_t, std::size_t, const std::byte*, bool, Stream) {
                ++chunk_calls;
                return true;
            },
            Stream{});
        SEPPIA_TEST_CHECK(!ok);
        SEPPIA_TEST_EQ(chunk_calls, 0);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_checksum_corrupt") >= 1u);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
    }

    {
        test::TempDir tmp("disk_c3_enospc_note");
        const Fingerprint fp = make_fp(0xC3000002ULL);
        const auto b1 = make_blob(128 * 1024, 0x11);
        const auto b2 = make_blob(128 * 1024, 0x22);
        auto store = disk::open(tmp.path(), 512 * 1024, fp);
        const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        perf::state().reset();
        {
            fault::Scope inject(
                fault::Rule{.point = fault::Point::disk_enospc, .byte_limit = 4096});
            SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({4, 5, 6}), b2).has_value());
        }
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_disk_enospc") >= 1u);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
        expect_blob(*store, *id1, b1);
    }

    {
        test::TempDir tmp("disk_c3_same_fp_peer_budget");
        const Fingerprint fp = make_fp(0xC3000003ULL);
        const auto b1 = make_blob(4096, 0x71);
        const auto b2 = make_blob(4096, 0x72);
        const auto b3 = make_blob(4096, 0x73);
        const std::size_t budget = 8192;
        auto proc_a = disk::open(tmp.path(), budget, fp);
        auto proc_b = disk::open(tmp.path(), budget, fp);
        SEPPIA_TEST_CHECK(proc_a->park_bytes(make_entry({101, 102}), b1).has_value());
        SEPPIA_TEST_CHECK(proc_a->park_bytes(make_entry({201, 202}), b2).has_value());
        SEPPIA_TEST_CHECK(proc_b->park_bytes(make_entry({301, 302}), b3).has_value());

        std::size_t kv_files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
            if (entry.path().extension() == ".kv") ++kv_files;
        }
        SEPPIA_TEST_CHECK(kv_files <= 2u);
    }
}

void test_v5_disk_artifact_rejected_and_swept() {
    test::TempDir tmp("disk_v5_sweep");
    const Fingerprint fp = make_fp(0x55556666ULL);
    const auto blob = make_blob(512, 0x3C);

    {
        auto store = disk::open(tmp.path(), std::size_t{1} << 20, fp);
        SEPPIA_TEST_CHECK(store->park_bytes(make_entry({10, 20, 30}), blob).has_value());
    }
    const auto kv_path = first_kv_file(tmp.path());
    {
        std::fstream f(kv_path, std::ios::in | std::ios::out | std::ios::binary);
        SEPPIA_TEST_CHECK(f.good());
        const uint32_t v5 = 5;
        char raw[4]{
            static_cast<char>(v5 & 0xFFu),
            static_cast<char>((v5 >> 8) & 0xFFu),
            static_cast<char>((v5 >> 16) & 0xFFu),
            static_cast<char>((v5 >> 24) & 0xFFu),
        };
        f.seekp(4, std::ios::beg);
        f.write(raw, 4);
        f.flush();
    }

    auto reopened = disk::open(tmp.path(), std::size_t{1} << 20, fp);
    SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 0);
    SEPPIA_TEST_CHECK(!reopened->find_prefix(std::vector<int32_t>{10, 20, 30}, 1).has_value());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
}

void test_inflight_tombstone_budget_and_dirlock_deferred_unlink() {
    test::TempDir tmp("disk_inflight_tombstone_budget");
    const Fingerprint fp = make_fp(0x88889999ULL);
    constexpr std::size_t k_blob_bytes = 64 * 1024;
    auto store = disk::open(tmp.path(), k_blob_bytes, fp);
    const auto b1 = make_blob(k_blob_bytes, 0x21);
    const auto b2 = make_blob(k_blob_bytes, 0x42);

    const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
    SEPPIA_TEST_CHECK(id1.has_value());

    std::binary_semaphore read_started{0};
    std::binary_semaphore allow_finish{0};
    std::atomic<bool> reader_ok{false};
    std::thread reader([&] {
        std::vector<std::byte> out(k_blob_bytes);
        bool first = true;
        const bool ok = store->restore_chunked(
            *id1, k_blob_bytes,
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream) {
                std::memcpy(out.data() + off, src, len);
                if (first) {
                    first = false;
                    read_started.release();
                    allow_finish.acquire();
                }
                return true;
            },
            nullptr);
        reader_ok.store(ok && out == b1, std::memory_order_release);
    });

    read_started.acquire();
    store->remove(*id1);
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, k_blob_bytes);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({4, 5, 6}), b2).has_value());
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, k_blob_bytes);

    allow_finish.release();
    reader.join();
    SEPPIA_TEST_CHECK(reader_ok.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, k_blob_bytes);

    const auto id2 = store->park_bytes(make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id2.has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, k_blob_bytes);
    expect_blob(*store, *id2, b2);
}

void test_park_chunked_bounded_streaming_and_rollback() {
    test::TempDir tmp("disk_park_chunked_stream");
    const Fingerprint fp = make_fp(0x77771234ULL);
    constexpr std::size_t k_blob_bytes = (std::size_t{9} << 20) + 777u;
    auto store = disk::open(tmp.path(), std::size_t{32} << 20, fp);
    const auto payload = make_blob(k_blob_bytes, 0x5E);

    std::size_t chunk_calls = 0;
    std::size_t max_chunk = 0;
    const auto id = store->park_chunked(
        make_entry({10, 20, 30, 40}), k_blob_bytes,
        [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream) {
            ++chunk_calls;
            max_chunk = std::max(max_chunk, len);
            std::memcpy(dst, payload.data() + off, len);
            return true;
        },
        Stream{});
    SEPPIA_TEST_CHECK(id.has_value());
    SEPPIA_TEST_CHECK(chunk_calls >= 3u);
    SEPPIA_TEST_CHECK(max_chunk <= (std::size_t{4} << 20));
    expect_blob(*store, *id, payload);

    const auto aborted = store->park_chunked(
        make_entry({50, 60, 70}), k_blob_bytes,
        [](std::size_t off, std::size_t, std::byte*, bool, Stream) { return off == 0; },
        Stream{});
    SEPPIA_TEST_CHECK(!aborted.has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    bool threw = false;
    try {
        (void)store->park_chunked(
            make_entry({80, 90, 100}), k_blob_bytes,
            [](std::size_t, std::size_t, std::byte*, bool, Stream) -> bool {
                throw std::runtime_error("injected stream chunk error");
            },
            Stream{});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
        SEPPIA_TEST_CHECK(os::path_utf8(entry.path().filename()).find(".tmp.") == std::string::npos);
    }
}

void test_w2d_header_only_over_budget_prune_and_foreign_safety() {
    test::TempDir tmp("disk_w2d_header_prune");
    const Fingerprint fp_own = make_fp(0xabcd1111ULL);
    const Fingerprint fp_peer = make_fp(0xabcd2222ULL);
    const auto blob = make_blob(512, 11);

    std::filesystem::path warm_path;
    std::filesystem::path old_conv_path;
    std::filesystem::path new_conv_path;
    std::filesystem::path peer_path;

    {
        auto own = disk::open(tmp.path(), 4096, fp_own);
        Entry warm = make_entry({10, 20, 30, 40});
        warm.warmed_prefix = true;
        SEPPIA_TEST_CHECK(own->park_bytes(warm, blob).has_value());
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (de.is_regular_file() && os::path_utf8(de.path().filename()).ends_with(".warm.kv")) {
                warm_path = de.path();
            }
        }
        SEPPIA_TEST_CHECK(!warm_path.empty());

        SEPPIA_TEST_CHECK(own->park_bytes(make_entry({1, 2, 3, 4}), blob).has_value());
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (de.is_regular_file() && de.path() != warm_path && de.path().extension() == ".kv") {
                old_conv_path = de.path();
            }
        }
        SEPPIA_TEST_CHECK(!old_conv_path.empty());

        SEPPIA_TEST_CHECK(own->park_bytes(make_entry({5, 6, 7, 8}), blob).has_value());
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (de.is_regular_file() && de.path() != warm_path && de.path() != old_conv_path &&
                de.path().extension() == ".kv") {
                new_conv_path = de.path();
            }
        }
        SEPPIA_TEST_CHECK(!new_conv_path.empty());
    }

    {
        auto peer = disk::open(tmp.path(), 4096, fp_peer);
        Entry peer_warm = make_entry({90, 91, 92});
        peer_warm.warmed_prefix = true;
        SEPPIA_TEST_CHECK(peer->park_bytes(peer_warm, blob).has_value());
        for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
            if (de.is_regular_file() && de.path() != warm_path && de.path() != old_conv_path &&
                de.path() != new_conv_path && de.path().extension() == ".kv") {
                peer_path = de.path();
            }
        }
        SEPPIA_TEST_CHECK(!peer_path.empty());
    }

    {
        std::fstream f(old_conv_path, std::ios::in | std::ios::out | std::ios::binary);
        SEPPIA_TEST_CHECK(f.good());
        f.seekp(128, std::ios::beg);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x55;
        f.seekp(128, std::ios::beg);
        f.write(&b, 1);
    }

    const auto now_ft = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(warm_path, now_ft - std::chrono::seconds(300));
    std::filesystem::last_write_time(old_conv_path, now_ft - std::chrono::seconds(200));
    std::filesystem::last_write_time(new_conv_path, now_ft - std::chrono::seconds(100));
    std::filesystem::last_write_time(peer_path, now_ft - std::chrono::seconds(50));

    const auto unrelated_file = tmp.child("readme.txt");
    const auto tiny_file = tmp.child("tiny.kv");
    const auto sub_dir = tmp.child("nested_dir");
    test::write_text_file(unrelated_file, "user content");
    test::write_text_file(tiny_file, "short");
    std::filesystem::create_directory(sub_dir);

    auto reopened = disk::open(tmp.path(), 3 * blob.size(), fp_own);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(old_conv_path));
    SEPPIA_TEST_CHECK(std::filesystem::exists(warm_path));
    SEPPIA_TEST_CHECK(std::filesystem::exists(new_conv_path));
    SEPPIA_TEST_CHECK(std::filesystem::exists(peer_path));
    SEPPIA_TEST_CHECK(std::filesystem::exists(unrelated_file));
    SEPPIA_TEST_CHECK(std::filesystem::exists(tiny_file));
    SEPPIA_TEST_CHECK(std::filesystem::is_directory(sub_dir));

    SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 2);
    SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, 2 * blob.size());
    SEPPIA_TEST_CHECK(reopened->find_prefix(std::vector<int32_t>{10, 20, 30, 40}, 2).has_value());
    SEPPIA_TEST_CHECK(reopened->find_prefix(std::vector<int32_t>{5, 6, 7, 8}, 2).has_value());
}

}

int main() {
    return seppia::test::run("tier_disk", [] {
        test_round_trip_and_prefix();
        test_lru_eviction_and_supersede();
        test_persistence_across_reopen();
        test_warmed_prefix_survives_conversation_parking();
        test_warming_replaces_exact_conversation();
        test_failed_eviction_does_not_publish();
        test_failed_write_after_eviction();
        test_failed_warm_replacement_keeps_snapshot();
        test_unremovable_snapshot_does_not_hide_shorter_prefix();
        test_layout_v3_metadata_and_corruption();
        test_protected_id_survives_park();
        test_tenant_ns_isolation_and_v3_persistence();
        test_direct_io_large_blob_image_isolation_and_dir_lock();
        test_adversarial_corruption_fingerprints_and_readonly_dir();
        test_budget_churn_and_longest_prefix();
        test_single_byte_payload_corruption_rejected();
        test_meta_checksum_and_stale_v4_self_heal();
        test_seam4_enospc_atomic_direct_and_buffered_and_tsan();
        test_layout_v5_rejects_stale_v4_and_preserves_shallow_prefix();
        test_wave_r2_multi_fingerprint_dir_budget_and_multiprocess_reinspect();
        test_chunked_restore_replaced_source();
        test_wave_r4_chunked_restore_cancel_and_eof_checksum_rollback();
        test_issue544_stale_namespace_startup_sweep_and_user_file_safety();
        test_unremovable_zombie_eviction_no_loop_and_symlink_safety();
        test_m2_disk_slot_id_concurrent_read_realloc_and_evicted_ids_tsan();
        test_eacces_unlink_path_aliasing_and_budget_cap();
        test_c3_verify_before_publish_enospc_and_peer_budget();
        test_v5_disk_artifact_rejected_and_swept();
        test_inflight_tombstone_budget_and_dirlock_deferred_unlink();
        test_park_chunked_bounded_streaming_and_rollback();
        test_w2d_header_only_over_budget_prune_and_foreign_safety();
    });
}
