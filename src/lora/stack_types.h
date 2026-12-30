#pragma once

#include "lora/lora.h"
#include "weights/io/gguf.h"
#include "weights/io/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::lora::detail {

struct AdapterConfig {
    std::optional<double> lora_alpha;
    bool use_rslora = false;
    std::unordered_map<std::string, double> alpha_pattern;
};

std::optional<double> metadata_alpha(const weights::safetensors::File& map,
                                     const std::filesystem::path& path);
double read_alpha_checked(const weights::safetensors::File& map, const std::filesystem::path& path,
                          std::string_view name);
AdapterConfig read_adapter_config(const std::filesystem::path& weights_path);
std::optional<double> config_alpha_for(const AdapterConfig& cfg, std::string_view stem) noexcept;

struct SourceFile {
    std::unique_ptr<weights::safetensors::File> st;
    std::unique_ptr<weights::gguf::File> gf;

    SourceFile() noexcept = default;
    SourceFile(const SourceFile&) = delete;
    SourceFile& operator=(const SourceFile&) = delete;
    SourceFile(SourceFile&&) noexcept = default;
    SourceFile& operator=(SourceFile&&) noexcept = default;

    bool is_gguf() const noexcept { return gf != nullptr; }

    const std::filesystem::path& path() const noexcept { return gf ? gf->path() : st->path(); }

    std::vector<float> read_f32(std::string_view name) const {
        return gf ? gf->read_f32(name) : st->read_f32(name);
    }

    const std::byte* raw_bf16_if_exact(std::string_view name, int dr, int dc,
                                       bool swap_halves) const;
    std::vector<uint16_t> read_bf16_2d(std::string_view name, int sr, int sc, int dr, int dc,
                                       bool swap_halves) const;
};

struct LoraNames {
    std::string down;
    std::string up;
    std::string mid;
};

struct KronNames {
    std::string w1;
    std::string w2;
    std::string w1_a;
    std::string w1_b;
    std::string w2_a;
    std::string w2_b;
    std::string t2;
};

struct LohaNames {
    std::string w1_a;
    std::string w1_b;
    std::string w2_a;
    std::string w2_b;
    std::string t1;
    std::string t2;
};

struct DiffNames {
    std::string delta;
};

using TensorNames = std::variant<LoraNames, KronNames, LohaNames, DiffNames>;

struct DenseAdapter {
    std::size_t file_idx = 0;
    AdapterKind kind = AdapterKind::lora;
    int row_offset = 0;
    int out_rows = 0;
    int in_cols = 0;
    bool swap_up_halves = false;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    float scale = 0.0f;
    std::string dora_name;
    bool dora_input_axis = false;
    int dora_elems = 0;
    int rank = 0;
    int rank_in = 0;
    int r1 = 0;
    int c1 = 0;
    int r2 = 0;
    int c2 = 0;
    int loha_r1 = 0;
    int loha_r2 = 0;
    TensorNames names;
};

struct MoeAdapter {
    std::size_t file_idx = 0;
    int row_offset = 0;
    int out_rows = 0;
    int in_cols = 0;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    float scale = 0.0f;
    int rank = 0;
    int a_experts = 0;
    int b_experts = 0;
    std::string t_down;
    std::string t_up;
};

using Entry = std::variant<DenseAdapter, MoeAdapter>;

struct BiasEntry {
    std::size_t file_idx = 0;
    std::string name;
    int row_offset = 0;
    int rows = 0;
    bool swap_halves = false;
    float strength = 1.0f;
};

struct ParsedAdapter {
    SourceFile source;
    std::vector<std::pair<std::string, Entry>> entries;
    std::vector<std::pair<std::string, BiasEntry>> bias_entries;
    FileStats stats;
    std::filesystem::path resolved_path;

    ParsedAdapter() noexcept = default;
    ParsedAdapter(const ParsedAdapter&) = delete;
    ParsedAdapter& operator=(const ParsedAdapter&) = delete;
    ParsedAdapter(ParsedAdapter&&) noexcept = default;
    ParsedAdapter& operator=(ParsedAdapter&&) noexcept = default;
};

std::unordered_map<std::string, const Linear*> index_linears(std::span<const Linear> linears);
ParsedAdapter parse_adapter_file(std::size_t file_idx, const File& file,
                                 const std::unordered_map<std::string, const Linear*>& by_key,
                                 const AliasTable* aliases, bool is_dynamic = false);
std::string join_samples(const std::vector<std::string>& samples);

}  // namespace seppia::lora::detail
