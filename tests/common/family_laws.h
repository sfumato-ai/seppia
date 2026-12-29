#pragma once

#include "matrix_ledger.h"
#include "synthetic/synthetic_api.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace seppia::test::laws {

struct LawConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> drafter_path;
    std::optional<std::filesystem::path> dflash2_drafter_path;
    std::optional<std::filesystem::path> quantized_drafter_path;
    draft::Kind quantized_drafter_kind = draft::Kind::none;
    std::optional<std::filesystem::path> lora_a_path;
    std::optional<std::filesystem::path> lora_b_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    const synthetic::SyntheticFamily* synthetic = nullptr;
    int32_t image_placeholder_token_id = -1;
    std::vector<int32_t> prompt_seed_tokens;
    int max_ctx_tokens = 2048;
    int long_prompt_tokens = 512;
    int decode_steps = 16;
    int max_observe_rows = 32;
    bool enforce_vram_budget = true;
    std::size_t vram_budget_bytes = synthetic::k_max_synthetic_vram_bytes;
    uint64_t seed = 0x5E991A42ULL;
};

void run_u1_solo_batch_graph_parity(const LawConfig& cfg, MatrixLedger& ledger);
void run_u2_chunk_reuse_park_parity(const LawConfig& cfg, MatrixLedger& ledger);
void run_u3_spec_tree_suffix_scratch(const LawConfig& cfg, MatrixLedger& ledger);
void run_u4_grammar_stream_contract(const LawConfig& cfg, MatrixLedger& ledger);
void run_u5_lora_tenant_isolation(const LawConfig& cfg, MatrixLedger& ledger);
void run_u6_sampling_logprobs_adversarial(const LawConfig& cfg, MatrixLedger& ledger);
void run_u7_vision_multimodal(const LawConfig& cfg, MatrixLedger& ledger);
void run_u8_lethal_intersection(const LawConfig& cfg, MatrixLedger& ledger);
void run_u9_cancel_mid_generation(const LawConfig& cfg, MatrixLedger& ledger);

void run_all_laws(const LawConfig& cfg, MatrixLedger& ledger);

}  // namespace seppia::test::laws
