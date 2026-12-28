#pragma once

#include "cuda/heap.h"
#include "models/nemochonk/internal.h"
#include "seppia/draft.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace seppia::models::nemochonk {

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path);

struct MtpWeights {
    cuda::Heap heap;
    MtpConfig cfg{};
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_pre_exp_norm = nullptr;
    const float* out_norm = nullptr;
    DsaWeights dsa{};
    bool has_indexer = false;
    DenseFfnWeights dense_ffn{};
    LatentMoeWeights moe{};
    uint64_t hash = 0;
};

std::unique_ptr<MtpWeights> load_mtp_weights(const Model& rt, const draft::Settings& settings,
                                             Stream stream);

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, const draft::Settings& settings,
                                                 int max_ctx_tokens);

std::unique_ptr<draft::Drafter> make_mtp_hybrid_drafter(Model& rt, const draft::Settings& settings,
                                                        int max_ctx_tokens);

}  // namespace seppia::models::nemochonk
