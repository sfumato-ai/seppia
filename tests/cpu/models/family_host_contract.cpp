#include "family_laws_host.h"
#include "gguf_writer.h"
#include "matrix_ledger.h"
#include "models/common/registry.h"
#include "synthetic/synthetic_api.h"
#include "test_support.h"

#include <stdexcept>

namespace {

using namespace seppia;

void run_inkling2_invalid_head_dim_reject(test::MatrixLedger& ledger) {
    const test::TempDir tmp("inkling2_bad_head_dim");
    const std::filesystem::path bad_gguf = tmp.path() / "bad_head_dim.gguf";
    test::GgufWriter w;
    w.header(0, 22);
    const std::string pfx = "inkling2_loop.";
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_u32(pfx + "block_count", 4u);
    w.kv_u32(pfx + "embedding_length", 256u);
    w.kv_u32(pfx + "attention.head_count", 4u);
    w.kv_u32(pfx + "attention.head_count_kv", 2u);
    w.kv_u32(pfx + "attention.key_length", 288u);
    w.kv_u32(pfx + "attention.value_length", 288u);
    w.kv_u32(pfx + "attention.key_length_swa", 288u);
    w.kv_u32(pfx + "attention.value_length_swa", 288u);
    w.kv_u32(pfx + "attention.relative_length", 16u);
    w.kv_u32(pfx + "attention.relative_extent", 64u);
    w.kv_u32(pfx + "attention.sliding_window", 64u);
    w.kv_u32(pfx + "shortconv.l_cache", 4u);
    w.kv_u32(pfx + "attn_res.block_size", 1u);
    w.kv_u32(pfx + "loop.start", 1u);
    w.kv_u32(pfx + "loop.end", 3u);
    w.kv_u32(pfx + "loop.count", 2u);
    w.kv_u32(pfx + "loop.gate_rank", 64u);
    w.kv_u32(pfx + "expert_count", 4u);
    w.kv_u32(pfx + "expert_used_count", 2u);
    w.kv_u32(pfx + "expert_feed_forward_length", 256u);
    w.kv_u32(pfx + "vocab_size", 1024u);
    w.pad_to(32);
    w.write_to(bad_gguf);

    bool threw_expected = false;
    try {
        (void)models::detect_model(bad_gguf);
    } catch (const std::runtime_error& e) {
        threw_expected =
            std::string_view(e.what()).find("invalid dynamic model dimensions") !=
            std::string_view::npos;
    }
    SEPPIA_TEST_CHECK(threw_expected);
    ledger.record_negative("M1", "inkling2", "reject_invalid_head_dim_288",
                           test::RejectionKind::exception, 1);
}

void run_all_host_contracts() {
    test::MatrixLedger ledger("family_host_contract");
    test::laws::run_family_caps_contract(ledger);
    test::laws::run_non_runtime_reject_contract(ledger);
    run_inkling2_invalid_head_dim_reject(ledger);
    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        const test::synthetic::SyntheticFamily* sf = test::synthetic::find_family(fam.id);
        SEPPIA_TEST_CHECK(sf != nullptr);
        test::laws::run_u4_host_contract(fam, sf, ledger);
    }
    test::laws::run_sdk_wire_replay_golden(ledger);
    SEPPIA_TEST_CHECK(ledger.recorded_count() > 0);
}

}  // namespace

int main() {
    return seppia::test::run("family_host_contract", [] { run_all_host_contracts(); });
}
