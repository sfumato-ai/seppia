#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::cuda {
class Uploader;
}

namespace seppia::weights::safetensors {
class File;
}

namespace seppia::weights::checkpoint {
class Bundle;
}

namespace seppia::lora {

enum class AdapterKind : uint8_t { lora, kron, loha, diff };

struct File {
    std::filesystem::path path;
    float strength = 1.0f;
};

struct Linear {
    std::string key;
    int rows = 0;
    int cols = 0;
    int base_rows = 0;
    bool has_bias = false;
    int experts = 0;
};

struct Alias {
    std::string target_key;
    int row_offset = 0;
    bool swap_up_halves = false;
};

struct GlobalAliasRule {
    std::string alias;
    std::string canonical;
    int row_offset = 0;
    bool swap_up_halves = false;
};

struct LayerAliasRule {
    std::string alias;
    std::string gguf_name;
    std::string hf_name;
    std::string fused_name;
    int fused_row_offset = 0;
    bool fuse_on_gguf = true;
    bool fuse_on_hf = false;
    std::uint32_t layer_mask_bit = 0;
    int row_offset = 0;
    bool force_gguf_prefix = false;
};

struct AliasTable {
    const weights::checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    int num_layers = 0;
    std::vector<std::uint32_t> layer_kinds;
    std::vector<GlobalAliasRule> globals;
    std::vector<LayerAliasRule> layer_rules;
    std::unordered_map<std::string, Alias> exact_aliases;
    std::string expected_arch;

    std::optional<Alias> resolve(std::string_view raw_key) const;
};
static_assert(!std::is_polymorphic_v<AliasTable>);

struct Factors {
    AdapterKind kind = AdapterKind::lora;
    int out_rows = 0;
    int row_offset = 0;
    float scale = 0.0f;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    const float* dora_scale = nullptr;
    bool dora_input_axis = false;

    struct Lora {
        const uint16_t* a;
        const uint16_t* b;
        int rank;
    };
    struct Kron {
        const uint16_t* w1;
        const uint16_t* w2;
        int r1;
        int c1;
        int r2;
        int c2;
        bool swap_halves;
    };
    struct Loha {
        const uint16_t* w1_a;
        const uint16_t* w1_b;
        const uint16_t* w2_a;
        const uint16_t* w2_b;
        int r1;
        int r2;
    };
    struct Diff {
        const uint16_t* delta;
    };
    union {
        Lora lora;
        Kron kron;
        Loha loha;
        Diff diff;
    };

    constexpr Factors() noexcept : lora{} {}

    static Factors make_lora(const uint16_t* a, const uint16_t* b, int rank, int out_rows,
                             float scale, float alpha_scale, float strength, int row_offset = 0,
                             const float* dora_scale = nullptr,
                             bool dora_input_axis = false) noexcept {
        Factors f{};
        f.kind = AdapterKind::lora;
        f.out_rows = out_rows;
        f.row_offset = row_offset;
        f.scale = scale;
        f.alpha_scale = alpha_scale;
        f.strength = strength;
        f.dora_scale = dora_scale;
        f.dora_input_axis = dora_input_axis;
        f.lora = {a, b, rank};
        return f;
    }

    static Factors make_kron(const uint16_t* w1, const uint16_t* w2, int r1, int c1, int r2,
                             int c2, bool swap_halves, float scale, float alpha_scale,
                             float strength, int row_offset = 0,
                             const float* dora_scale = nullptr,
                             bool dora_input_axis = false) noexcept {
        Factors f{};
        f.kind = AdapterKind::kron;
        f.out_rows = r1 * r2;
        f.row_offset = row_offset;
        f.scale = scale;
        f.alpha_scale = alpha_scale;
        f.strength = strength;
        f.dora_scale = dora_scale;
        f.dora_input_axis = dora_input_axis;
        f.kron = {w1, w2, r1, c1, r2, c2, swap_halves};
        return f;
    }

    static Factors make_loha(const uint16_t* w1_a, const uint16_t* w1_b, const uint16_t* w2_a,
                             const uint16_t* w2_b, int r1, int r2, int out_rows, float scale,
                             float alpha_scale, float strength, int row_offset = 0,
                             const float* dora_scale = nullptr,
                             bool dora_input_axis = false) noexcept {
        Factors f{};
        f.kind = AdapterKind::loha;
        f.out_rows = out_rows;
        f.row_offset = row_offset;
        f.scale = scale;
        f.alpha_scale = alpha_scale;
        f.strength = strength;
        f.dora_scale = dora_scale;
        f.dora_input_axis = dora_input_axis;
        f.loha = {w1_a, w1_b, w2_a, w2_b, r1, r2};
        return f;
    }

    static Factors make_diff(const uint16_t* delta, int out_rows, float scale, float strength,
                             int row_offset = 0, const float* dora_scale = nullptr,
                             bool dora_input_axis = false) noexcept {
        Factors f{};
        f.kind = AdapterKind::diff;
        f.out_rows = out_rows;
        f.row_offset = row_offset;
        f.scale = scale;
        f.alpha_scale = 1.0f;
        f.strength = strength;
        f.dora_scale = dora_scale;
        f.dora_input_axis = dora_input_axis;
        f.diff = {delta};
        return f;
    }
};
static_assert(std::is_default_constructible_v<Factors>);
static_assert(std::is_trivially_copyable_v<Factors>);
static_assert(!std::is_polymorphic_v<Factors>);

struct MoeFactors {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int a_experts = 0;
    int b_experts = 0;
    int rank = 0;
    int out_rows = 0;
    int row_offset = 0;
    float scale = 0.0f;
};
static_assert(std::is_default_constructible_v<MoeFactors>);
static_assert(std::is_trivially_copyable_v<MoeFactors>);
static_assert(!std::is_polymorphic_v<MoeFactors>);

struct HostFactors {
    std::vector<std::byte> storage;
    std::vector<Factors> items;

    HostFactors() = default;
    HostFactors(const HostFactors&) = delete;
    HostFactors& operator=(const HostFactors&) = delete;
    HostFactors(HostFactors&&) noexcept = default;
    HostFactors& operator=(HostFactors&&) noexcept = default;
};

struct FileStats {
    std::size_t matched_adapters = 0;
    std::size_t skipped_tensors = 0;
    uint64_t matched_params = 0;
    uint64_t skipped_params = 0;
    std::vector<std::string> skipped_samples;
};

struct Stack {
    struct Impl;
    std::vector<File> files;
    std::vector<FileStats> stats;
    std::unique_ptr<Impl> impl;

    Stack();
    ~Stack();
    Stack(const Stack&) = delete;
    Stack& operator=(const Stack&) = delete;
    Stack(Stack&&) noexcept;
    Stack& operator=(Stack&&) noexcept;
};

enum class KeyRole : uint8_t {
    lora_down,
    lora_up,
    lora_mid,
    lokr_w1,
    lokr_w2,
    lokr_w1_a,
    lokr_w1_b,
    lokr_w2_a,
    lokr_w2_b,
    lokr_t2,
    hada_w1_a,
    hada_w1_b,
    hada_w2_a,
    hada_w2_b,
    hada_t1,
    hada_t2,
    diff,
    diff_b,
    alpha,
    dora_scale,
};

struct ParsedKey {
    std::string_view stem;
    std::string_view adapter_name;
    KeyRole role = KeyRole::lora_down;
};

bool parse_layer_key(std::string_view key, int layers, int& layer, std::string_view& part) noexcept;
std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept;
std::string_view strip_prefixes(std::string_view sv) noexcept;
inline std::string_view strip_weight_suffix(std::string_view sv) noexcept {
    constexpr std::string_view k_sfx = ".weight";
    if (sv.ends_with(k_sfx) && sv.size() > k_sfx.size()) {
        return sv.substr(0, sv.size() - k_sfx.size());
    }
    return sv;
}
float resolve_scale(const weights::safetensors::File& map, const std::filesystem::path& path,
                    std::string_view stem, std::string_view adapter_name, int rank,
                    float strength);

struct FactorLayout {
    std::size_t resident_bytes = 0;
    std::size_t stage_bytes = 0;
};

using AdapterFiles = std::span<const std::pair<std::filesystem::path, float>>;

Stack open_folded(AdapterFiles adapters, std::span<const Linear> linears,
                  const AliasTable* aliases = nullptr);
FactorLayout factor_layout(const Stack& stack);
Stack open(std::span<const File> files, std::span<const Linear> linears,
           const AliasTable* aliases = nullptr);
const Linear* active_linear(const Stack& stack, std::string_view key) noexcept;
inline bool has_entries(const Stack& stack, std::string_view key) noexcept {
    return active_linear(stack, key) != nullptr;
}
bool has_bias_entries(const Stack& stack, std::string_view key) noexcept;
std::vector<std::string> matched_targets(const Stack& stack);
void verify_all_applied(const Stack& stack, const std::unordered_set<std::string>& applied,
                        std::string_view context);
std::size_t factor_bytes(const Stack& stack, std::string_view key);
std::vector<Factors> read_factors(const Stack& stack, std::string_view key, void* memory,
                                  Stream stream, cuda::Uploader* uploader = nullptr);
std::vector<Factors> read_factors_host(const Stack& stack, std::string_view key,
                                       std::byte* host_dst, std::uintptr_t va_base);
HostFactors read_host(const Stack& stack, std::string_view key);
std::size_t moe_factor_bytes(const Stack& stack, std::string_view key);
std::vector<MoeFactors> read_moe_factors_host(const Stack& stack, std::string_view key,
                                              std::byte* host_dst, std::uintptr_t va_base);
std::vector<MoeFactors> read_moe_factors(const Stack& stack, std::string_view key, void* memory,
                                         Stream stream, cuda::Uploader* uploader = nullptr);
void fold_bias(const Stack& stack, std::string_view key, std::span<float> host_bias);

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept;
uint64_t hash(const Factors& f) noexcept;
uint64_t hash_files(uint64_t seed,
                    std::span<const std::pair<std::filesystem::path, float>> loras) noexcept;
bool try_slice_factors(std::span<const Factors> src, int row_begin, int count,
                       std::vector<Factors>& dst);
uint32_t seed_of(std::string_view key) noexcept;

void fold_f32(float* w, int rows, int cols, std::span<const Factors> factors, Stream stream,
              void* scratch = nullptr, std::size_t scratch_bytes = 0);
void fold_bf16(void* w_bf16, int rows, int cols, std::span<const Factors> factors, Stream stream,
               void* scratch = nullptr, std::size_t scratch_bytes = 0);

}  // namespace seppia::lora
