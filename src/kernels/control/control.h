#pragma once

#include "seppia/model_config.h"
#include "seppia/types.h"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::control {

inline constexpr int k_max_decode_rows = 8;
inline constexpr int k_max_draft_tokens = 7;
inline constexpr int k_sliding_window = 1024;
inline constexpr int k_kv_dim = 1024;
inline constexpr int k_conv_cols[4] = {k_kv_dim, k_kv_dim, 2304, 2304};
inline constexpr int k_conv_row_floats = 2 * k_kv_dim + 2 * 2304;

struct Geometry {
    int num_visits = 48;
    int sliding_visits = 40;
    int hidden = 2304;
    int kv_dim = 1024;

    constexpr int conv_row_floats() const noexcept { return 2 * kv_dim + 2 * hidden; }
    constexpr bool is_supported_geom() const noexcept {
        return num_visits == 48 && sliding_visits == 40 && hidden == 2304 && kv_dim == 1024;
    }

    static constexpr Geometry from(const ModelConfig& cfg) noexcept {
        return Geometry{
            .num_visits = cfg.effective_visits(),
            .sliding_visits = cfg.sliding_visits,
            .hidden = cfg.hidden,
            .kv_dim = cfg.kv_dim(),
        };
    }
};

using ConditionalHandle = uint64_t;

struct StatePtrs {
    float* conv[4]{};
    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    int64_t* ring_pos = nullptr;
    Geometry geom{};
};

struct StepUndo {
    float* conv = nullptr;
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t* pos = nullptr;
};

struct VerifyBackup {
    float* conv[4]{};
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t* pos = nullptr;
};

inline constexpr int k_max_verify_widths = 4;

struct Widths {
    int n = 0;
    int w[k_max_verify_widths]{};
};

struct VerifyRecord {
    int32_t m = 0;
    int32_t accepted = 0;
    int32_t next = 0;
    int32_t drafts[k_max_draft_tokens]{};
};

static_assert(std::is_trivially_copyable_v<Geometry>);
static_assert(std::is_trivially_copyable_v<StatePtrs>);
static_assert(std::is_trivially_copyable_v<StepUndo>);
static_assert(std::is_trivially_copyable_v<VerifyBackup>);
static_assert(std::is_trivially_copyable_v<Widths>);
static_assert(std::is_trivially_copyable_v<VerifyRecord>);

void set_step_inputs(const int32_t* tokens_host, int m, int position, int64_t* token_dev,
                     int64_t* pos_dev, Stream stream);

void chain_advance(const int32_t* sampled_dev, int64_t* token_dev, int64_t* pos_dev, int position,
                   int32_t* host_token_mapped, const StatePtrs& state, const StepUndo& undo,
                   Stream stream);

void chain_undo(const StatePtrs& state, const StepUndo& undo, int position, Stream stream);

void verify_save(const StatePtrs& state, const VerifyBackup& backup, const int64_t* pos_dev,
                 int pos_host, int m, Stream stream);

void verify_rollback(const StatePtrs& state, const VerifyBackup& backup,
                     const float* const hist[4], const int64_t* pos_dev, int pos_host,
                     const int32_t* accepted_dev, int commit_host, int m, Stream stream);

void verify_select(const float* conf_dev, const int32_t* drafts_dev, const int32_t* count_dev,
                   int max_draft_tokens, float threshold, const Widths& widths, int64_t* token_dev,
                   int32_t* m_out_dev, ConditionalHandle handle, Stream stream);

void width_select(const int32_t* m_dev, const Widths& widths, ConditionalHandle handle,
                  Stream stream);

void verify_publish(const int32_t* m_dev, const int32_t* accepted_dev, const int32_t* next_dev,
                    const int64_t* token_dev, VerifyRecord* rec_mapped, Stream stream);

}  // namespace seppia::kernels::control
