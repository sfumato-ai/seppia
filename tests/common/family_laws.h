#pragma once

#include "matrix_ledger.h"
#include "synthetic/synthetic_api.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace seppia::test::laws {

inline constexpr std::array<int, 5> k_synthetic_batch_sweep = {2, 3, 4, 8, 16};
inline constexpr std::array<int, 19> k_synthetic_chunk_sweep = {
    1, 8, 9, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65, 128, 255, 256, 257, 512};
inline constexpr std::array<int, 3> k_real_weight_batch_sweep = {2, 3, 4};
inline constexpr std::array<int, 4> k_real_weight_chunk_sweep = {1, 32, 33, 65};

struct LawConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> drafter_path;
    std::optional<std::filesystem::path> dflash2_drafter_path;
    std::optional<std::filesystem::path> quantized_drafter_path;
    spec::Kind quantized_drafter_kind = spec::Kind::none;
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
    std::span<const int> batch_sizes = k_synthetic_batch_sweep;
    std::span<const int> chunk_sizes = k_synthetic_chunk_sweep;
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
