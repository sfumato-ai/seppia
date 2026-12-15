#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/convert.h"
#include "core/gguf.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::lora {
namespace {

constexpr std::size_t k_role_count = static_cast<std::size_t>(KeyRole::dora_scale) + 1;

constexpr std::size_t role_idx(KeyRole r) noexcept { return static_cast<std::size_t>(r); }

bool is_adapter_storage(weights::Storage s) noexcept {
    return s == weights::Storage::f32 || s == weights::Storage::f16 ||
           s == weights::Storage::bf16 || s == weights::Storage::fp8_e4m3;
}

bool is_gguf_float_storage(weights::Storage s) noexcept {
    return s == weights::Storage::f32 || s == weights::Storage::f16 ||
           s == weights::Storage::bf16;
}

std::string format_shape(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

std::string dot_to_under(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (const char c : sv) out.push_back(c == '.' ? '_' : c);
    return out;
}

template <class T>
void swap_halves_vec(std::vector<T>& v, std::size_t rows, std::size_t cols, std::string_view name) {
    if ((rows & 1u) != 0) {
        throw std::runtime_error("lora: swap_row_halves requires even row count for " +
                                 std::string(name));
    }
    const auto half = static_cast<std::ptrdiff_t>((rows / 2) * cols);
    const auto total = static_cast<std::ptrdiff_t>(rows * cols);
    std::rotate(v.begin(), v.begin() + half, v.begin() + total);
}

std::vector<float> matmul_f32(const float* a, int m, int k, const float* b, int n,
                              bool trans_a = false) {
    std::vector<float> out(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                const double av = static_cast<double>(
                    trans_a ? a[static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + i]
                            : a[static_cast<std::size_t>(i) * static_cast<std::size_t>(k) + p]);
                const double bv = static_cast<double>(
                    b[static_cast<std::size_t>(p) * static_cast<std::size_t>(n) + j]);
                acc += av * bv;
            }
            out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + j] =
                static_cast<float>(acc);
        }
    }
    return out;
}

std::vector<uint16_t> to_bf16_padded(const std::vector<float>& src, int sr, int sc, int dr, int dc,
                                     bool swap_halves, std::string_view name) {
    std::vector<uint16_t> out(static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc), 0u);
    for (int r = 0; r < sr; ++r) {
        for (int c = 0; c < sc; ++c) {
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(dc) + c] =
                f32_to_bf16(src[static_cast<std::size_t>(r) * static_cast<std::size_t>(sc) + c]);
        }
    }
    if (swap_halves) {
        swap_halves_vec(out, static_cast<std::size_t>(sr), static_cast<std::size_t>(dc), name);
    }
    return out;
}

struct SourceFile {
    std::unique_ptr<safetensors::File> st;
    std::unique_ptr<gguf::File> gf;
    detail::AdapterConfig cfg{};

    bool is_gguf() const noexcept { return gf != nullptr; }

    const std::filesystem::path& path() const noexcept { return gf ? gf->path() : st->path(); }

    std::vector<float> read_f32(std::string_view name) const {
        return gf ? gf->read_f32(name) : st->read_f32(name);
    }

    const std::byte* raw_bf16_if_exact(std::string_view name, int dr, int dc,
                                       bool swap_halves) const {
        if (swap_halves) return nullptr;
        const std::size_t need =
            static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc) * sizeof(uint16_t);
        if (gf) {
            const gguf::TensorInfo& t = gf->require(name);
            if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
            if (t.ne.size() == 2 && t.ne[0] == dc && t.ne[1] == dr) return t.data;
            if (t.ne.size() == 3 && t.ne[0] == dc &&
                t.ne[1] * t.ne[2] == static_cast<int64_t>(dr)) {
                return t.data;
            }
            if (t.ne.size() == 1 && dr == 1 && t.ne[0] == dc) return t.data;
            return nullptr;
        }
        const safetensors::TensorInfo& t = st->require(name);
        if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
        if (t.shape.size() == 2 && t.shape[0] == dr && t.shape[1] == dc) return t.data;
        if (t.shape.size() == 3 && t.shape[0] * t.shape[1] == static_cast<int64_t>(dr) &&
            t.shape[2] == dc) {
            return t.data;
        }
        return nullptr;
    }

    std::vector<uint16_t> read_bf16_2d(std::string_view name, int sr, int sc, int dr, int dc,
                                       bool swap_halves) const {
        const auto sru = static_cast<std::size_t>(sr);
        const auto scu = static_cast<std::size_t>(sc);
        const auto dru = static_cast<std::size_t>(dr);
        const auto dcu = static_cast<std::size_t>(dc);
        std::vector<uint16_t> out(dru * dcu, 0u);

        const std::byte* raw_bf = nullptr;
        if (gf) {
            const gguf::TensorInfo& t = gf->require(name);
            if (t.storage == weights::Storage::bf16 && t.bytes == sru * scu * sizeof(uint16_t)) {
                raw_bf = t.data;
            }
        } else {
            const safetensors::TensorInfo& t = st->require(name);
            if (t.storage == weights::Storage::bf16 && t.bytes == sru * scu * sizeof(uint16_t)) {
                raw_bf = t.data;
            }
        }
        if (raw_bf != nullptr) {
            if (scu == dcu) {
                std::memcpy(out.data(), raw_bf, sru * scu * sizeof(uint16_t));
            } else {
                for (std::size_t r = 0; r < sru; ++r) {
                    std::memcpy(out.data() + r * dcu, raw_bf + r * scu * sizeof(uint16_t),
                                scu * sizeof(uint16_t));
                }
            }
            if (swap_halves) swap_halves_vec(out, sru, dcu, name);
            return out;
        }
        return to_bf16_padded(read_f32(name), sr, sc, dr, dc, swap_halves, name);
    }
};

struct TargetMatch {
    const Linear* linear = nullptr;
    int row_offset = 0;
    bool swap_up_halves = false;
    bool from_alias = false;
};

struct StemGroup {
    TargetMatch target{};
    std::string adapter_name;
    std::array<std::string, k_role_count> tensors{};
    std::string peft_alpha;

    bool has(KeyRole r) const noexcept { return !tensors[role_idx(r)].empty(); }
    const std::string& at(KeyRole r) const noexcept { return tensors[role_idx(r)]; }
};

struct Entry {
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
    int a_experts = 0;
    int b_experts = 0;
    int r1 = 0;
    int c1 = 0;
    int r2 = 0;
    int c2 = 0;
    int loha_r1 = 0;
    int loha_r2 = 0;
    std::string t0;
    std::string t1;
    std::string t2;
    std::string t3;
    std::string t4;
    std::string t5;
    std::string t6;
};

struct BiasEntry {
    std::size_t file_idx = 0;
    std::string name;
    int row_offset = 0;
    int rows = 0;
    bool swap_halves = false;
    float strength = 1.0f;
};

struct PlannedItem {
    AdapterKind kind = AdapterKind::lora;
    int row_offset = 0;
    int out_rows = 0;
    int in_cols = 0;
    int pad_rank = 0;
    float scale = 0.0f;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    bool dora_input_axis = false;
    int dora_elems = 0;
    int r1 = 0;
    int c1 = 0;
    int r2 = 0;
    int c2 = 0;
    bool swap_kron_halves = false;
    int loha_r1 = 0;
    int loha_r2 = 0;
    const Entry* entry = nullptr;
};

void check_out_rows(const std::string& where, int actual, const Linear& lin, int row_offset,
                    bool from_alias) {
    if (from_alias) {
        if (row_offset < 0 || actual < 1 || static_cast<int64_t>(row_offset) + actual > lin.rows) {
            throw std::runtime_error(where + "sliced rows " + std::to_string(actual) +
                                     " at row_offset " + std::to_string(row_offset) +
                                     " exceeds [" + std::to_string(lin.rows) + ", " +
                                     std::to_string(lin.cols) + "]");
        }
        return;
    }
    const bool exact = (actual == lin.rows);
    const bool prefix = (lin.base_rows > 0 && lin.rows > lin.base_rows && actual == lin.base_rows);
    if (!exact && !prefix) {
        throw std::runtime_error(where + "output rows " + std::to_string(actual) +
                                 " does not match linear [" + std::to_string(lin.rows) + ", " +
                                 std::to_string(lin.cols) + "]");
    }
}

void check_2d_storage(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    if (v.shape.size() != 2 || v.shape[0] < 1 || v.shape[1] < 1) {
        throw std::runtime_error(where + "tensor '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected 2-D");
    }
}

void check_tucker_1x1(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    const bool ok2 = v.shape.size() == 2 && v.shape[0] >= 1 && v.shape[1] >= 1;
    const bool ok4 = v.shape.size() == 4 && v.shape[0] >= 1 && v.shape[1] >= 1 &&
                     v.shape[2] == 1 && v.shape[3] == 1;
    if (!ok2 && !ok4) {
        throw std::runtime_error(where + "Tucker tensor '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected [r_a, r_b] or [r_a, r_b, 1, 1]");
    }
}

bool is_overlay_tensor(std::string_view name, const KeyPolicy& policy,
                       const std::unordered_map<std::string, const Linear*>& by_key) {
    if (policy.is_overlay && policy.is_overlay(policy.ctx, name)) return true;
    const std::string_view bare = strip_prefixes(name);
    for (const std::string_view sfx : {".weight", ".weight_scale", ".comfy_quant"}) {
        if (!bare.ends_with(sfx)) continue;
        if (by_key.contains(std::string(bare.substr(0, bare.size() - sfx.size())))) return true;
    }
    return false;
}

const Linear* lookup_linear(const std::unordered_map<std::string, const Linear*>& by_key,
                            std::string_view key) {
    if (const auto it = by_key.find(std::string(key)); it != by_key.end()) return it->second;
    const std::string_view bare = strip_prefixes(key);
    if (bare != key) {
        if (const auto it = by_key.find(std::string(bare)); it != by_key.end()) return it->second;
    }
    return nullptr;
}

TargetMatch resolve_target(std::string_view raw_stem,
                           const std::unordered_map<std::string, const Linear*>& by_key,
                           const KeyPolicy& policy) {
    const std::string_view canonical = strip_prefixes(raw_stem);
    if (const Linear* lin = lookup_linear(by_key, canonical)) return {lin, 0, false, false};
    if (canonical != raw_stem) {
        if (const Linear* lin = lookup_linear(by_key, raw_stem)) return {lin, 0, false, false};
    }
    if (policy.alias) {
        std::optional<Alias> alias = policy.alias(policy.ctx, canonical);
        if (!alias && canonical != raw_stem) alias = policy.alias(policy.ctx, raw_stem);
        if (alias) {
            if (const Linear* lin = lookup_linear(by_key, alias->target_key)) {
                return {lin, alias->row_offset, alias->swap_up_halves, true};
            }
        }
    }
    return {};
}

void record_skip(FileStats& st, const std::string& name, uint64_t numel) {
    ++st.skipped_tensors;
    st.skipped_params += numel;
    if (st.skipped_samples.size() < 3) st.skipped_samples.push_back(name);
}

std::string join_samples(const std::vector<std::string>& samples) {
    std::string out;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i > 0) out += ", ";
        out += samples[i];
    }
    return out;
}

void validate_dora(const std::string& where, const safetensors::File& map, const std::string& name,
                   int out_rows, int in_cols, bool& input_axis, int& elems) {
    const safetensors::TensorInfo& v = map.require(name);
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "dora_scale '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    const bool out_1d = v.shape.size() == 1 && v.shape[0] == out_rows;
    const bool out_2d = v.shape.size() == 2 && v.shape[0] == out_rows && v.shape[1] == 1;
    const bool out_4d = v.shape.size() == 4 && v.shape[0] == out_rows && v.shape[1] == 1 &&
                        v.shape[2] == 1 && v.shape[3] == 1;
    const bool in_2d = v.shape.size() == 2 && v.shape[0] == 1 && v.shape[1] == in_cols;
    if (out_1d || out_2d || out_4d) {
        input_axis = false;
        elems = out_rows;
    } else if (in_2d) {
        input_axis = true;
        elems = in_cols;
    } else {
        throw std::runtime_error(where + "dora_scale '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected [" +
                                 std::to_string(out_rows) + "] or [1, " +
                                 std::to_string(in_cols) + "]");
    }
    for (const float x : map.read_f32(name)) {
        if (!std::isfinite(x)) {
            throw std::runtime_error(where + "non-finite value in dora_scale '" + name + "'");
        }
    }
}

void check_3d_storage(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    if (v.shape.size() != 3 || v.shape[0] < 1 || v.shape[1] < 1 || v.shape[2] < 1) {
        throw std::runtime_error(where + "tensor '" + name + "' has shape " + format_shape(v.shape) +
                                 ", expected 3-D [experts, rows, cols]");
    }
}

void parse_lora_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha,
                      std::optional<double> cfg_alpha, std::optional<double> meta_alpha,
                      bool use_rslora, float strength, Entry& e) {
    if (!g.has(KeyRole::lora_down) || !g.has(KeyRole::lora_up)) {
        throw std::runtime_error(where + "incomplete LoRA pair (missing down or up weight)");
    }
    const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lora_down));
    const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lora_up));

    int rank_in = 0;
    int rank_out = 0;
    int out_rows = 0;
    if (lin.experts > 0) {
        check_3d_storage(where, g.at(KeyRole::lora_down), va);
        check_3d_storage(where, g.at(KeyRole::lora_up), vb);
        const int ea = static_cast<int>(va.shape[0]);
        const int eb = static_cast<int>(vb.shape[0]);
        if ((ea != lin.experts && ea != 1) || (eb != lin.experts && eb != 1)) {
            throw std::runtime_error(where + "batched expert count mismatch: lora_A=" +
                                     format_shape(va.shape) + " lora_B=" + format_shape(vb.shape) +
                                     ", expected experts=" + std::to_string(lin.experts) + " or 1");
        }
        if (va.shape[2] != lin.cols) {
            throw std::runtime_error(where + "lora_A is " + format_shape(va.shape) +
                                     ", expected [experts|1, rank, " + std::to_string(lin.cols) +
                                     "]");
        }
        if (g.has(KeyRole::lora_mid) || g.has(KeyRole::dora_scale) || g.target.swap_up_halves) {
            throw std::runtime_error(where +
                                     "3-D batched MoE LoRA does not support lora_mid/DoRA/swap");
        }
        rank_in = static_cast<int>(va.shape[1]);
        out_rows = static_cast<int>(vb.shape[1]);
        rank_out = static_cast<int>(vb.shape[2]);
        e.a_experts = ea;
        e.b_experts = eb;
    } else {
        check_2d_storage(where, g.at(KeyRole::lora_down), va);
        check_2d_storage(where, g.at(KeyRole::lora_up), vb);
        if (va.shape[1] != lin.cols) {
            throw std::runtime_error(where + "lora_A is " + format_shape(va.shape) +
                                     ", expected [rank, " + std::to_string(lin.cols) + "]");
        }
        rank_in = static_cast<int>(va.shape[0]);
        out_rows = static_cast<int>(vb.shape[0]);
        rank_out = static_cast<int>(vb.shape[1]);
    }

    check_out_rows(where, out_rows, lin, g.target.row_offset, g.target.from_alias);
    if (g.has(KeyRole::lora_mid)) {
        const safetensors::TensorInfo& vm = map.require(g.at(KeyRole::lora_mid));
        check_tucker_1x1(where, g.at(KeyRole::lora_mid), vm);
        if (vm.shape[0] != rank_out || vm.shape[1] != rank_in) {
            throw std::runtime_error(where + "lora_mid shape " + format_shape(vm.shape) +
                                     " disagrees with ranks");
        }
        e.t2 = g.at(KeyRole::lora_mid);
    } else if (rank_in != rank_out) {
        throw std::runtime_error(where + "lora_B rank " + std::to_string(rank_out) +
                                 " != lora_A rank " + std::to_string(rank_in));
    }
    const double alpha =
        tensor_alpha.value_or(cfg_alpha.value_or(meta_alpha.value_or(static_cast<double>(rank_in))));
    const double denom = use_rslora ? std::sqrt(static_cast<double>(rank_in))
                                    : static_cast<double>(rank_in);
    e.kind = AdapterKind::lora;
    e.out_rows = out_rows;
    e.rank = rank_out;
    e.rank_in = rank_in;
    e.alpha_scale = static_cast<float>(alpha / denom);
    e.scale = static_cast<float>(static_cast<double>(strength) * (alpha / denom));
    e.t0 = g.at(KeyRole::lora_down);
    e.t1 = g.at(KeyRole::lora_up);
}

void parse_kron_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha, float strength,
                      Entry& e) {
    const bool w1_dir = g.has(KeyRole::lokr_w1);
    const bool w1_dec = g.has(KeyRole::lokr_w1_a) || g.has(KeyRole::lokr_w1_b);
    const bool w2_dir = g.has(KeyRole::lokr_w2);
    const bool w2_dec =
        g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) || g.has(KeyRole::lokr_t2);
    if ((w1_dir == w1_dec) || (w2_dir == w2_dec) ||
        (w1_dec && (!g.has(KeyRole::lokr_w1_a) || !g.has(KeyRole::lokr_w1_b))) ||
        (w2_dec && (!g.has(KeyRole::lokr_w2_a) || !g.has(KeyRole::lokr_w2_b)))) {
        throw std::runtime_error(where + "incomplete or conflicting LoKr tensors");
    }
    int dim = 0;
    if (w1_dir) {
        const safetensors::TensorInfo& v = map.require(g.at(KeyRole::lokr_w1));
        check_2d_storage(where, g.at(KeyRole::lokr_w1), v);
        e.r1 = static_cast<int>(v.shape[0]);
        e.c1 = static_cast<int>(v.shape[1]);
        e.t0 = g.at(KeyRole::lokr_w1);
    } else {
        const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lokr_w1_a));
        const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lokr_w1_b));
        check_2d_storage(where, g.at(KeyRole::lokr_w1_a), va);
        check_2d_storage(where, g.at(KeyRole::lokr_w1_b), vb);
        if (va.shape[1] != vb.shape[0]) {
            throw std::runtime_error(where + "lokr_w1_a/b inner rank mismatch");
        }
        e.r1 = static_cast<int>(va.shape[0]);
        e.c1 = static_cast<int>(vb.shape[1]);
        dim = static_cast<int>(vb.shape[0]);
        e.t2 = g.at(KeyRole::lokr_w1_a);
        e.t3 = g.at(KeyRole::lokr_w1_b);
    }
    if (w2_dir) {
        const safetensors::TensorInfo& v = map.require(g.at(KeyRole::lokr_w2));
        check_2d_storage(where, g.at(KeyRole::lokr_w2), v);
        e.r2 = static_cast<int>(v.shape[0]);
        e.c2 = static_cast<int>(v.shape[1]);
        e.t1 = g.at(KeyRole::lokr_w2);
    } else {
        const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lokr_w2_a));
        const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lokr_w2_b));
        check_2d_storage(where, g.at(KeyRole::lokr_w2_a), va);
        check_2d_storage(where, g.at(KeyRole::lokr_w2_b), vb);
        if (g.has(KeyRole::lokr_t2)) {
            const safetensors::TensorInfo& vt = map.require(g.at(KeyRole::lokr_t2));
            check_tucker_1x1(where, g.at(KeyRole::lokr_t2), vt);
            if (va.shape[0] != vt.shape[0] || vb.shape[0] != vt.shape[1]) {
                throw std::runtime_error(where + "lokr_t2 shape disagrees with lokr_w2_a/b");
            }
            e.r2 = static_cast<int>(va.shape[1]);
            e.c2 = static_cast<int>(vb.shape[1]);
            dim = static_cast<int>(vb.shape[0]);
            e.t6 = g.at(KeyRole::lokr_t2);
        } else {
            if (va.shape[1] != vb.shape[0]) {
                throw std::runtime_error(where + "lokr_w2_a/b inner rank mismatch");
            }
            e.r2 = static_cast<int>(va.shape[0]);
            e.c2 = static_cast<int>(vb.shape[1]);
            dim = static_cast<int>(vb.shape[0]);
        }
        e.t4 = g.at(KeyRole::lokr_w2_a);
        e.t5 = g.at(KeyRole::lokr_w2_b);
    }
    if (static_cast<int64_t>(e.c1) * e.c2 != lin.cols) {
        throw std::runtime_error(where + "LoKr input cols mismatch");
    }
    const int64_t kron_rows = static_cast<int64_t>(e.r1) * e.r2;
    if (kron_rows <= 0 || kron_rows > lin.rows) {
        throw std::runtime_error(where + "LoKr output rows exceed linear");
    }
    check_out_rows(where, static_cast<int>(kron_rows), lin, g.target.row_offset,
                   g.target.from_alias);
    if (e.swap_up_halves && (kron_rows % 2 != 0)) {
        throw std::runtime_error(where + "LoKr swap_up_halves requires even output rows");
    }
    const double alpha_sc = (dim > 0 && tensor_alpha) ? (*tensor_alpha / static_cast<double>(dim)) : 1.0;
    e.kind = AdapterKind::kron;
    e.out_rows = static_cast<int>(kron_rows);
    e.alpha_scale = static_cast<float>(alpha_sc);
    e.scale = static_cast<float>(static_cast<double>(strength) * alpha_sc);
}

void parse_loha_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha, float strength,
                      Entry& e) {
    if (!g.has(KeyRole::hada_w1_a) || !g.has(KeyRole::hada_w1_b) || !g.has(KeyRole::hada_w2_a) ||
        !g.has(KeyRole::hada_w2_b) || (g.has(KeyRole::hada_t1) != g.has(KeyRole::hada_t2))) {
        throw std::runtime_error(where + "incomplete LoHa tensors");
    }
    const safetensors::TensorInfo& w1a = map.require(g.at(KeyRole::hada_w1_a));
    const safetensors::TensorInfo& w1b = map.require(g.at(KeyRole::hada_w1_b));
    const safetensors::TensorInfo& w2a = map.require(g.at(KeyRole::hada_w2_a));
    const safetensors::TensorInfo& w2b = map.require(g.at(KeyRole::hada_w2_b));
    check_2d_storage(where, g.at(KeyRole::hada_w1_a), w1a);
    check_2d_storage(where, g.at(KeyRole::hada_w1_b), w1b);
    check_2d_storage(where, g.at(KeyRole::hada_w2_a), w2a);
    check_2d_storage(where, g.at(KeyRole::hada_w2_b), w2b);
    int out_rows = 0;
    if (g.has(KeyRole::hada_t1)) {
        const safetensors::TensorInfo& t1 = map.require(g.at(KeyRole::hada_t1));
        const safetensors::TensorInfo& t2 = map.require(g.at(KeyRole::hada_t2));
        check_tucker_1x1(where, g.at(KeyRole::hada_t1), t1);
        check_tucker_1x1(where, g.at(KeyRole::hada_t2), t2);
        if (w1a.shape[0] != t1.shape[0] || w1b.shape[0] != t1.shape[1] || w1b.shape[1] != lin.cols ||
            w2a.shape[0] != t2.shape[0] || w2b.shape[0] != t2.shape[1] || w2b.shape[1] != lin.cols ||
            w1a.shape[1] != w2a.shape[1]) {
            throw std::runtime_error(where + "Tucker LoHa shape mismatch");
        }
        out_rows = static_cast<int>(w1a.shape[1]);
        e.loha_r1 = static_cast<int>(w1b.shape[0]);
        e.loha_r2 = static_cast<int>(w2b.shape[0]);
        e.t4 = g.at(KeyRole::hada_t1);
        e.t5 = g.at(KeyRole::hada_t2);
    } else {
        if (w1a.shape[1] != w1b.shape[0] || w1b.shape[1] != lin.cols ||
            w2a.shape[1] != w2b.shape[0] || w2b.shape[1] != lin.cols ||
            w1a.shape[0] != w2a.shape[0]) {
            throw std::runtime_error(where + "LoHa shape mismatch");
        }
        out_rows = static_cast<int>(w1a.shape[0]);
        e.loha_r1 = static_cast<int>(w1b.shape[0]);
        e.loha_r2 = static_cast<int>(w2b.shape[0]);
    }
    check_out_rows(where, out_rows, lin, g.target.row_offset, g.target.from_alias);
    const double alpha_sc = tensor_alpha ? (*tensor_alpha / static_cast<double>(e.loha_r1)) : 1.0;
    e.kind = AdapterKind::loha;
    e.out_rows = out_rows;
    e.alpha_scale = static_cast<float>(alpha_sc);
    e.scale = static_cast<float>(static_cast<double>(strength) * alpha_sc);
    e.t0 = g.at(KeyRole::hada_w1_a);
    e.t1 = g.at(KeyRole::hada_w1_b);
    e.t2 = g.at(KeyRole::hada_w2_a);
    e.t3 = g.at(KeyRole::hada_w2_b);
}

std::vector<uint16_t> build_lora_a(const SourceFile& src, const Entry& e, int pad_rank) {
    if (e.t2.empty()) {
        return src.read_bf16_2d(e.t0, e.rank, e.in_cols, pad_rank, e.in_cols, false);
    }
    const auto a = src.read_f32(e.t0);
    const auto m = src.read_f32(e.t2);
    const auto eff = matmul_f32(m.data(), e.rank, e.rank_in, a.data(), e.in_cols, false);
    return to_bf16_padded(eff, e.rank, e.in_cols, pad_rank, e.in_cols, false, e.t0);
}

std::vector<uint16_t> build_kron_w1(const SourceFile& src, const Entry& e, bool swap_now) {
    if (!e.t0.empty()) return src.read_bf16_2d(e.t0, e.r1, e.c1, e.r1, e.c1, swap_now);
    const auto a = src.read_f32(e.t2);
    const auto b = src.read_f32(e.t3);
    const int k = static_cast<int>(src.st->require(e.t2).shape[1]);
    const auto prod = matmul_f32(a.data(), e.r1, k, b.data(), e.c1, false);
    return to_bf16_padded(prod, e.r1, e.c1, e.r1, e.c1, swap_now, e.t2);
}

std::vector<uint16_t> build_kron_w2(const SourceFile& src, const Entry& e) {
    if (!e.t1.empty()) return src.read_bf16_2d(e.t1, e.r2, e.c2, e.r2, e.c2, false);
    const auto a = src.read_f32(e.t4);
    const auto b = src.read_f32(e.t5);
    if (e.t6.empty()) {
        const int k = static_cast<int>(src.st->require(e.t4).shape[1]);
        const auto prod = matmul_f32(a.data(), e.r2, k, b.data(), e.c2, false);
        return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, e.t4);
    }
    const safetensors::TensorInfo& vt = src.st->require(e.t6);
    const int ra = static_cast<int>(vt.shape[0]);
    const int rb = static_cast<int>(vt.shape[1]);
    const auto t = src.read_f32(e.t6);
    const auto at = matmul_f32(a.data(), e.r2, ra, t.data(), rb, true);
    const auto prod = matmul_f32(at.data(), e.r2, rb, b.data(), e.c2, false);
    return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, e.t6);
}

std::vector<uint16_t> build_loha_wa(const SourceFile& src, const std::string& wa_name,
                                    const std::string& t_name, int out_rows, int rank,
                                    bool swap_halves) {
    if (t_name.empty()) {
        return src.read_bf16_2d(wa_name, out_rows, rank, out_rows, rank, swap_halves);
    }
    const safetensors::TensorInfo& vt = src.st->require(t_name);
    const auto wa = src.read_f32(wa_name);
    const auto t = src.read_f32(t_name);
    const auto eff = matmul_f32(wa.data(), out_rows, static_cast<int>(vt.shape[0]), t.data(),
                                static_cast<int>(vt.shape[1]), true);
    return to_bf16_padded(eff, out_rows, static_cast<int>(vt.shape[1]), out_rows,
                          static_cast<int>(vt.shape[1]), swap_halves, wa_name);
}

std::vector<float> build_dora(const SourceFile& src, const Entry& e) {
    std::vector<float> d = src.read_f32(e.dora_name);
    if (!e.dora_input_axis && e.swap_up_halves) {
        swap_halves_vec(d, static_cast<std::size_t>(e.out_rows), 1, e.dora_name);
    }
    return d;
}

std::size_t bf16_aligned_bytes(int64_t r, int64_t c) noexcept {
    return math::align_up(static_cast<std::size_t>(r) * static_cast<std::size_t>(c) * sizeof(uint16_t),
                          detail::k_align_bytes);
}

bool is_gguf_file(const std::filesystem::path& path) {
    const os::FileHandle fh = os::open_readonly(path);
    std::byte magic[4]{};
    bool is_gguf = false;
    try {
        os::pread_all(fh, 0, sizeof(magic), magic);
        is_gguf = (std::memcmp(magic, "GGUF", 4) == 0);
    } catch (const std::exception&) {
        os::close_file(fh);
        return false;
    }
    os::close_file(fh);
    return is_gguf;
}

std::filesystem::path resolve_adapter_path(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        const std::filesystem::path candidate = path / "adapter_model.safetensors";
        if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
        throw std::runtime_error(os::path_utf8(path) +
                                 ": LoRA directory does not contain adapter_model.safetensors");
    }
    return path;
}

double read_gguf_alpha(const gguf::File& gf, const std::filesystem::path& path) {
    double alpha = 0.0;
    if (const auto v_f64 = gf.kv_f64("adapter.lora.alpha")) {
        alpha = *v_f64;
    } else if (const auto v_i64 = gf.kv_i64("adapter.lora.alpha")) {
        alpha = static_cast<double>(*v_i64);
    } else if (const auto v_u64 = gf.kv_u64("adapter.lora.alpha")) {
        alpha = static_cast<double>(*v_u64);
    }
    if (!std::isfinite(alpha) || alpha < 0.0) {
        throw std::runtime_error(os::path_utf8(path) + ": invalid adapter.lora.alpha");
    }
    return alpha;
}

}  // namespace

struct Stack::Impl {
    std::vector<Linear> linears;
    std::vector<SourceFile> sources;
    std::unordered_map<std::string, std::vector<Entry>> by_target;
    std::unordered_map<std::string, std::vector<BiasEntry>> bias_by_target;
};

Stack::Stack() : impl(std::make_unique<Impl>()) {}
Stack::~Stack() = default;
Stack::Stack(Stack&&) noexcept = default;
Stack& Stack::operator=(Stack&&) noexcept = default;

namespace {

void load_gguf_file(Stack::Impl& impl, std::size_t file_idx, const File& file,
                    const std::filesystem::path& resolved_path,
                    const std::unordered_map<std::string, const Linear*>& by_key,
                    const KeyPolicy& policy, FileStats& st) {
    SourceFile src{};
    src.gf = std::make_unique<gguf::File>(resolved_path);
    const gguf::File& gf = *src.gf;
    const std::string ps = os::path_utf8(resolved_path);
    SEPPIA_CHECK(gf.kv_string("general.type") == std::optional<std::string_view>("adapter") &&
                     gf.kv_string("adapter.type") == std::optional<std::string_view>("lora"),
                 ps + ": not a llama.cpp LoRA adapter GGUF");
    if (!policy.expected_arch.empty()) {
        const auto got = gf.kv_string("general.architecture");
        SEPPIA_CHECK(got == std::optional<std::string_view>(policy.expected_arch),
                     ps + ": LoRA architecture '" +
                         (got ? std::string(*got) : std::string("<missing>")) +
                         "' does not match model '" + policy.expected_arch + "'");
    }
    const double alpha = read_gguf_alpha(gf, resolved_path);
    bool claimed_by_policy = false;

    std::unordered_map<std::string, StemGroup> groups;
    std::vector<std::string> stem_order;
    for (const gguf::TensorInfo& ti : gf.tensors()) {
        const std::string_view nm = ti.name;
        KeyRole role = KeyRole::lora_down;
        std::string_view stem;
        if (nm.ends_with(".lora_a") && nm.size() > 7) {
            stem = nm.substr(0, nm.size() - 7);
            role = KeyRole::lora_down;
        } else if (nm.ends_with(".lora_b") && nm.size() > 7) {
            stem = nm.substr(0, nm.size() - 7);
            role = KeyRole::lora_up;
        } else {
            if (is_overlay_tensor(nm, policy, by_key) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, nm))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(st, ti.name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const TargetMatch match = resolve_target(stem, by_key, policy);
        if (!match.linear) {
            if ((policy.is_overlay && policy.is_overlay(policy.ctx, nm)) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, nm))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(st, ti.name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const std::string stem_key(stem);
        auto [git, inserted] = groups.try_emplace(stem_key);
        if (inserted) {
            git->second.target = match;
            stem_order.push_back(stem_key);
        }
        std::string& slot = git->second.tensors[role_idx(role)];
        if (!slot.empty()) {
            throw std::runtime_error(ps + ": duplicate tensor '" + ti.name + "'");
        }
        slot = ti.name;
    }

    for (const std::string& stem : stem_order) {
        const StemGroup& g = groups.at(stem);
        const Linear& lin = *g.target.linear;
        const std::string where = ps + ": key '" + stem + "': ";
        if (!g.has(KeyRole::lora_down) || !g.has(KeyRole::lora_up)) {
            throw std::runtime_error(where + "incomplete GGUF LoRA pair");
        }
        const gguf::TensorInfo& ta = gf.require(g.at(KeyRole::lora_down));
        const gguf::TensorInfo& tb = gf.require(g.at(KeyRole::lora_up));
        SEPPIA_CHECK(is_gguf_float_storage(ta.storage) && is_gguf_float_storage(tb.storage),
                     where + "GGUF LoRA tensors must be F32, F16, or BF16");
        int cols = 0;
        int rank_a = 0;
        int a_experts = 0;
        int rank_b = 0;
        int rows = 0;
        int b_experts = 0;
        if (lin.experts > 0) {
            if (ta.ne.size() != 3 || tb.ne.size() != 3) {
                throw std::runtime_error(where + "batched MoE GGUF LoRA requires 3-D tensors");
            }
            cols = static_cast<int>(ta.ne[0]);
            rank_a = static_cast<int>(ta.ne[1]);
            a_experts = static_cast<int>(ta.ne[2]);
            rank_b = static_cast<int>(tb.ne[0]);
            rows = static_cast<int>(tb.ne[1]);
            b_experts = static_cast<int>(tb.ne[2]);
            SEPPIA_CHECK((a_experts == lin.experts || a_experts == 1) &&
                             (b_experts == lin.experts || b_experts == 1),
                         where + "GGUF batched expert count mismatch");
        } else {
            if (ta.ne.size() == 2) {
                cols = static_cast<int>(ta.ne[0]);
                rank_a = static_cast<int>(ta.ne[1]);
            } else if (ta.ne.size() == 1) {
                cols = static_cast<int>(ta.ne[0]);
                rank_a = 1;
            } else {
                throw std::runtime_error(where + "lora_a has shape " + format_shape(ta.ne) +
                                         ", expected [cols, rank] or [cols]");
            }
            if (tb.ne.size() == 2) {
                rank_b = static_cast<int>(tb.ne[0]);
                rows = static_cast<int>(tb.ne[1]);
            } else if (tb.ne.size() == 1 && rank_a == 1) {
                rank_b = 1;
                rows = static_cast<int>(tb.ne[0]);
            } else {
                throw std::runtime_error(where + "lora_b has shape " + format_shape(tb.ne) +
                                         ", expected [rank, rows]");
            }
        }
        SEPPIA_CHECK(rank_a > 0 && rank_a == rank_b && cols == lin.cols,
                     where + "LoRA shape mismatch: lora_a=" + format_shape(ta.ne) +
                         " lora_b=" + format_shape(tb.ne) + " target=[" +
                         std::to_string(lin.rows) + ", " + std::to_string(lin.cols) + "]");
        check_out_rows(where, rows, lin, g.target.row_offset, g.target.from_alias);

        const double alpha_sc = alpha > 0.0 ? (alpha / static_cast<double>(rank_a)) : 1.0;
        Entry e{};
        e.file_idx = file_idx;
        e.kind = AdapterKind::lora;
        e.row_offset = g.target.row_offset;
        e.out_rows = rows;
        e.in_cols = lin.cols;
        e.swap_up_halves = g.target.swap_up_halves;
        e.alpha_scale = static_cast<float>(alpha_sc);
        e.strength = file.strength;
        e.scale = static_cast<float>(static_cast<double>(file.strength) * alpha_sc);
        e.rank = rank_a;
        e.rank_in = rank_a;
        e.a_experts = a_experts;
        e.b_experts = b_experts;
        e.t0 = ta.name;
        e.t1 = tb.name;

        const std::string bare_target(strip_prefixes(lin.key));
        impl.by_target[bare_target].push_back(std::move(e));
        ++st.matched_adapters;
        st.matched_params += static_cast<uint64_t>(ta.numel()) + static_cast<uint64_t>(tb.numel());
    }

    if (st.matched_adapters == 0 && !claimed_by_policy) {
        throw std::runtime_error(
            ps + ": 0 adapter tensors matched the model (skipped " +
            std::to_string(st.skipped_tensors) + " tensors" +
            (st.skipped_samples.empty() ? "" : (", e.g. " + join_samples(st.skipped_samples))) +
            "); check model architecture");
    }
    impl.sources.push_back(std::move(src));
}

void load_safetensors_file(Stack::Impl& impl, std::size_t file_idx, const File& file,
                           const std::filesystem::path& resolved_path,
                           const std::unordered_map<std::string, const Linear*>& by_key,
                           const KeyPolicy& policy, FileStats& st) {
    SourceFile src{};
    src.st = std::make_unique<safetensors::File>(resolved_path);
    src.cfg = detail::read_adapter_config(resolved_path);
    const safetensors::File& map = *src.st;
    const std::optional<double> meta_alpha = detail::metadata_alpha(map, resolved_path);
    const std::string ps = os::path_utf8(resolved_path);
    bool claimed_by_policy = false;

    std::unordered_map<std::string, StemGroup> groups;
    std::vector<std::string> stem_order;
    std::vector<std::pair<std::string, ParsedKey>> alphas;

    for (const safetensors::TensorInfo& ti : map.tensors()) {
        const std::string& name = ti.name;
        const std::optional<ParsedKey> pk = parse_adapter_key(name);
        if (!pk) {
            if (is_overlay_tensor(name, policy, by_key) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(st, name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        if (pk->role == KeyRole::alpha) {
            alphas.emplace_back(name, *pk);
            continue;
        }
        const TargetMatch match = resolve_target(pk->stem, by_key, policy);
        if (!match.linear) {
            if ((policy.is_overlay && policy.is_overlay(policy.ctx, name)) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(st, name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const std::string stem_key(pk->stem);
        auto [git, inserted] = groups.try_emplace(stem_key);
        if (inserted) {
            git->second.target = match;
            stem_order.push_back(stem_key);
        }
        StemGroup& g = git->second;
        if (!pk->adapter_name.empty()) {
            if (g.adapter_name.empty()) {
                g.adapter_name = std::string(pk->adapter_name);
            } else if (g.adapter_name != pk->adapter_name) {
                throw std::runtime_error(ps + ": stem '" + stem_key +
                                         "' has conflicting PEFT adapters '" + g.adapter_name +
                                         "' and '" + std::string(pk->adapter_name) + "'");
            }
        }
        std::string& slot = g.tensors[role_idx(pk->role)];
        if (!slot.empty()) {
            throw std::runtime_error(ps + ": duplicate tensor '" + name + "' (conflicts with '" +
                                     slot + "')");
        }
        slot = name;
    }

    for (const auto& [name, pk] : alphas) {
        if (const auto git = groups.find(std::string(pk.stem)); git != groups.end()) {
            git->second.tensors[role_idx(KeyRole::alpha)] = name;
            continue;
        }
        if (const std::size_t dot = pk.stem.rfind('.'); dot != std::string_view::npos) {
            const std::string base(pk.stem.substr(0, dot));
            if (const auto git = groups.find(base);
                git != groups.end() && !git->second.adapter_name.empty() &&
                git->second.adapter_name == pk.stem.substr(dot + 1)) {
                git->second.peft_alpha = name;
                continue;
            }
        }
        if (resolve_target(pk.stem, by_key, policy).linear != nullptr) {
            throw std::runtime_error(ps + ": orphaned .alpha tensor '" + name +
                                     "' on matched linear");
        }
        if (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name)) {
            claimed_by_policy = true;
            continue;
        }
        record_skip(st, name, static_cast<uint64_t>(map.require(name).numel()));
    }

    for (const std::string& stem : stem_order) {
        const StemGroup& g = groups.at(stem);
        const Linear& lin = *g.target.linear;
        const std::string bare_target(strip_prefixes(lin.key));
        const std::string where = ps + ": key '" + stem + "': ";

        const bool has_lora =
            g.has(KeyRole::lora_down) || g.has(KeyRole::lora_up) || g.has(KeyRole::lora_mid);
        const bool has_kron = g.has(KeyRole::lokr_w1) || g.has(KeyRole::lokr_w2) ||
                              g.has(KeyRole::lokr_w1_a) || g.has(KeyRole::lokr_w1_b) ||
                              g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) ||
                              g.has(KeyRole::lokr_t2);
        const bool has_loha = g.has(KeyRole::hada_w1_a) || g.has(KeyRole::hada_w1_b) ||
                              g.has(KeyRole::hada_w2_a) || g.has(KeyRole::hada_w2_b) ||
                              g.has(KeyRole::hada_t1) || g.has(KeyRole::hada_t2);
        const bool has_diff = g.has(KeyRole::diff);
        const bool has_diff_b = g.has(KeyRole::diff_b);
        const int family_count =
            static_cast<int>(has_lora) + static_cast<int>(has_kron) +
            static_cast<int>(has_loha) + static_cast<int>(has_diff);
        if (family_count > 1) {
            throw std::runtime_error(where + "conflicting adapter types on the same linear");
        }
        if (family_count == 0 && !has_diff_b) {
            throw std::runtime_error(where + "orphaned modifier tensor without adapter weights");
        }
        if (g.has(KeyRole::dora_scale) && family_count == 0) {
            throw std::runtime_error(where + "orphaned dora_scale without adapter weights");
        }
        if ((!g.peft_alpha.empty() || g.has(KeyRole::alpha)) && family_count == 0) {
            throw std::runtime_error(where + "orphaned .alpha without adapter weights");
        }

        std::optional<double> tensor_alpha;
        if (!g.peft_alpha.empty()) {
            tensor_alpha = detail::read_alpha_checked(map, resolved_path, g.peft_alpha);
        } else if (g.has(KeyRole::alpha)) {
            tensor_alpha = detail::read_alpha_checked(map, resolved_path, g.at(KeyRole::alpha));
        }
        const std::optional<double> cfg_alpha = detail::config_alpha_for(src.cfg, stem);

        uint64_t params = 0;
        for (const std::string& tn : g.tensors) {
            if (!tn.empty()) params += static_cast<uint64_t>(map.require(tn).numel());
        }
        if (!g.peft_alpha.empty()) {
            params += static_cast<uint64_t>(map.require(g.peft_alpha).numel());
        }

        if (family_count == 1) {
            Entry e{};
            e.file_idx = file_idx;
            e.row_offset = g.target.row_offset;
            e.in_cols = lin.cols;
            e.swap_up_halves = g.target.swap_up_halves;
            e.strength = file.strength;
            if (has_lora) {
                parse_lora_entry(where, map, g, lin, tensor_alpha, cfg_alpha, meta_alpha,
                                 src.cfg.use_rslora, file.strength, e);
            } else if (has_kron) {
                parse_kron_entry(where, map, g, lin, tensor_alpha, file.strength, e);
            } else if (has_loha) {
                parse_loha_entry(where, map, g, lin, tensor_alpha, file.strength, e);
            } else {
                const safetensors::TensorInfo& vd = map.require(g.at(KeyRole::diff));
                check_2d_storage(where, g.at(KeyRole::diff), vd);
                if (vd.shape[1] != lin.cols) {
                    throw std::runtime_error(where + "diff cols mismatch");
                }
                check_out_rows(where, static_cast<int>(vd.shape[0]), lin, g.target.row_offset,
                               g.target.from_alias);
                e.kind = AdapterKind::diff;
                e.out_rows = static_cast<int>(vd.shape[0]);
                e.scale = file.strength;
                e.t0 = g.at(KeyRole::diff);
            }
            if (g.has(KeyRole::dora_scale)) {
                e.dora_name = g.at(KeyRole::dora_scale);
                validate_dora(where, map, e.dora_name, e.out_rows, lin.cols, e.dora_input_axis,
                              e.dora_elems);
            }
            impl.by_target[bare_target].push_back(std::move(e));
        }

        bool bias_matched = false;
        if (has_diff_b) {
            const std::string& bn = g.at(KeyRole::diff_b);
            const safetensors::TensorInfo& vb = map.require(bn);
            if (!lin.has_bias) {
                params -= static_cast<uint64_t>(vb.numel());
                record_skip(st, bn, static_cast<uint64_t>(vb.numel()));
            } else {
                if (!vb.storage.has_value() || !is_adapter_storage(*vb.storage) ||
                    vb.shape.size() != 1 || vb.shape[0] < 1) {
                    throw std::runtime_error(where + "diff_b '" + bn + "' must be 1-D float/FP8");
                }
                check_out_rows(where, static_cast<int>(vb.shape[0]), lin, g.target.row_offset,
                               g.target.from_alias);
                if (g.target.swap_up_halves && (vb.shape[0] % 2 != 0)) {
                    throw std::runtime_error(where + "diff_b swap_up_halves requires even length");
                }
                impl.bias_by_target[bare_target].push_back(
                    {file_idx, bn, g.target.row_offset, static_cast<int>(vb.shape[0]),
                     g.target.swap_up_halves, file.strength});
                bias_matched = true;
            }
        }
        if (family_count == 1 || bias_matched) {
            ++st.matched_adapters;
            st.matched_params += params;
        }
    }

    if (st.matched_adapters == 0 && !claimed_by_policy) {
        throw std::runtime_error(
            ps + ": 0 adapter tensors matched the model (skipped " +
            std::to_string(st.skipped_tensors) + " tensors" +
            (st.skipped_samples.empty() ? "" : (", e.g. " + join_samples(st.skipped_samples))) +
            "); check model architecture");
    }
    impl.sources.push_back(std::move(src));
}

std::vector<PlannedItem> plan_target(const Stack& stack, Apply apply, std::string_view key) {
    std::vector<PlannedItem> out;
    if (!stack.impl) return out;
    const std::string bare(strip_prefixes(key));
    const auto it = stack.impl->by_target.find(bare);
    if (it == stack.impl->by_target.end()) return out;

    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
        const int pad_r =
            (e.kind == AdapterKind::lora && (e.in_cols % 8) == 0)
                ? static_cast<int>(math::align_up(static_cast<std::size_t>(e.rank), std::size_t{8}))
                : e.rank;
        PlannedItem item{};
        item.kind = e.kind;
        item.row_offset = e.row_offset;
        item.out_rows = e.out_rows;
        item.in_cols = e.in_cols;
        item.pad_rank = pad_r;
        item.scale = e.scale;
        item.alpha_scale = e.alpha_scale;
        item.strength = e.strength;
        item.dora_input_axis = e.dora_input_axis;
        item.dora_elems = e.dora_elems;
        item.r1 = e.r1;
        item.c1 = e.c1;
        item.r2 = e.r2;
        item.c2 = e.c2;
        item.swap_kron_halves =
            (e.kind == AdapterKind::kron) && e.swap_up_halves && (e.r1 % 2 != 0);
        item.loha_r1 = e.loha_r1;
        item.loha_r2 = e.loha_r2;
        item.entry = &e;
        out.push_back(item);
    }
    return out;
}

template <class EmitBf16, class EmitRaw, class EmitF32>
std::vector<Factors> emit_planned(const Stack& stack, const std::vector<PlannedItem>& items,
                                  EmitBf16&& emit_bf16, EmitRaw&& emit_raw, EmitF32&& emit_f32) {
    auto emit_view = [&](const SourceFile& src, const std::string& name, int sr, int sc, int dr,
                         int dc, bool swap_halves) {
        if (const std::byte* raw = src.raw_bf16_if_exact(name, dr, dc, swap_halves)) {
            const std::size_t bytes =
                static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc) * sizeof(uint16_t);
            return emit_raw(raw, bytes);
        }
        return emit_bf16(src.read_bf16_2d(name, sr, sc, dr, dc, swap_halves));
    };

    std::vector<Factors> out;
    out.reserve(items.size());
    for (const PlannedItem& p : items) {
        const Entry& e = *p.entry;
        const SourceFile& src = stack.impl->sources[e.file_idx];
        const float* dora_ptr = p.dora_elems > 0 ? emit_f32(build_dora(src, e)) : nullptr;
        switch (p.kind) {
            case AdapterKind::lora: {
                const uint16_t* a =
                    e.t2.empty() ? emit_view(src, e.t0, e.rank, p.in_cols, p.pad_rank, p.in_cols, false)
                                 : emit_bf16(build_lora_a(src, e, p.pad_rank));
                const uint16_t* b =
                    emit_view(src, e.t1, p.out_rows, e.rank, p.out_rows, p.pad_rank,
                              e.swap_up_halves);
                out.push_back(Factors::make_lora(a, b, p.pad_rank, p.out_rows, p.scale,
                                                 p.alpha_scale, p.strength, p.row_offset, dora_ptr,
                                                 p.dora_input_axis));
                break;
            }
            case AdapterKind::kron: {
                const bool swap_w1 = e.swap_up_halves && (e.r1 % 2 == 0);
                const uint16_t* w1 =
                    !e.t0.empty() ? emit_view(src, e.t0, e.r1, e.c1, e.r1, e.c1, swap_w1)
                                  : emit_bf16(build_kron_w1(src, e, swap_w1));
                const uint16_t* w2 =
                    !e.t1.empty() ? emit_view(src, e.t1, e.r2, e.c2, e.r2, e.c2, false)
                                  : emit_bf16(build_kron_w2(src, e));
                out.push_back(Factors::make_kron(w1, w2, e.r1, e.c1, e.r2, e.c2, p.swap_kron_halves,
                                                 p.scale, p.alpha_scale, p.strength, p.row_offset,
                                                 dora_ptr, p.dora_input_axis));
                break;
            }
            case AdapterKind::loha: {
                const uint16_t* w1_a =
                    e.t4.empty() ? emit_view(src, e.t0, p.out_rows, p.loha_r1, p.out_rows,
                                             p.loha_r1, e.swap_up_halves)
                                 : emit_bf16(build_loha_wa(src, e.t0, e.t4, p.out_rows, p.loha_r1,
                                                           e.swap_up_halves));
                const uint16_t* w1_b =
                    emit_view(src, e.t1, p.loha_r1, p.in_cols, p.loha_r1, p.in_cols, false);
                const uint16_t* w2_a =
                    e.t5.empty() ? emit_view(src, e.t2, p.out_rows, p.loha_r2, p.out_rows,
                                             p.loha_r2, e.swap_up_halves)
                                 : emit_bf16(build_loha_wa(src, e.t2, e.t5, p.out_rows, p.loha_r2,
                                                           e.swap_up_halves));
                const uint16_t* w2_b =
                    emit_view(src, e.t3, p.loha_r2, p.in_cols, p.loha_r2, p.in_cols, false);
                out.push_back(Factors::make_loha(w1_a, w1_b, w2_a, w2_b, p.loha_r1, p.loha_r2,
                                                 p.out_rows, p.scale, p.alpha_scale, p.strength,
                                                 p.row_offset, dora_ptr, p.dora_input_axis));
                break;
            }
            case AdapterKind::diff: {
                const uint16_t* delta = emit_view(src, e.t0, p.out_rows, p.in_cols, p.out_rows,
                                                  p.in_cols, e.swap_up_halves);
                out.push_back(Factors::make_diff(delta, p.out_rows, p.scale, p.strength,
                                                 p.row_offset, dora_ptr, p.dora_input_axis));
                break;
            }
        }
    }
    return out;
}

}  // namespace

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy) {
    Stack stack;
    stack.files.assign(files.begin(), files.end());
    stack.stats.resize(files.size());
    stack.impl->linears.assign(linears.begin(), linears.end());
    stack.impl->sources.reserve(files.size());

    std::unordered_map<std::string, const Linear*> by_key;
    by_key.reserve(linears.size() * 6);
    for (const Linear& lin : stack.impl->linears) {
        const std::string bare_str(strip_prefixes(lin.key));
        const std::string bare_stem(strip_weight_suffix(bare_str));
        const std::string under = dot_to_under(bare_stem);
        by_key.emplace(lin.key, &lin);
        by_key.emplace(bare_str, &lin);
        by_key.emplace(bare_stem, &lin);
        by_key.emplace("lora_unet_" + under, &lin);
        by_key.emplace("lycoris_" + under, &lin);
        by_key.emplace("lora_transformer_" + under, &lin);
    }

    for (std::size_t file_idx = 0; file_idx < files.size(); ++file_idx) {
        const File& file = files[file_idx];
        if (!std::isfinite(file.strength)) {
            throw std::runtime_error(os::path_utf8(file.path) + ": non-finite LoRA strength");
        }
        const std::filesystem::path resolved = resolve_adapter_path(file.path);
        FileStats& st = stack.stats[file_idx];
        if (is_gguf_file(resolved)) {
            load_gguf_file(*stack.impl, file_idx, file, resolved, by_key, policy, st);
        } else {
            load_safetensors_file(*stack.impl, file_idx, file, resolved, by_key, policy, st);
        }
        if (st.matched_adapters > 0 && st.skipped_tensors > 0) {
            const uint64_t total_p = st.matched_params + st.skipped_params;
            const double pct =
                total_p > 0 ? (100.0 * static_cast<double>(st.skipped_params) /
                               static_cast<double>(total_p))
                            : 0.0;
            char msg[384];
            std::snprintf(msg, sizeof(msg),
                          "lora: %s: loaded %zu adapter(s); skipped %zu unmatched tensor(s) "
                          "(%.1f%% of params, e.g. %s)",
                          os::path_utf8(resolved.filename()).c_str(), st.matched_adapters,
                          st.skipped_tensors, pct, join_samples(st.skipped_samples).c_str());
            log::info(msg);
        }
    }
    return stack;
}

bool has_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
    if (!stack.impl) return false;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return false;
    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
        return true;
    }
    return false;
}

bool has_bias_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
    if (!stack.impl) return false;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return false;
    for (const BiasEntry& b : it->second) {
        if (stack.files[b.file_idx].apply == apply && b.strength != 0.0f) return true;
    }
    return false;
}

std::vector<std::string> matched_targets(const Stack& stack, Apply apply) {
    std::vector<std::string> out;
    if (!stack.impl) return out;
    for (const auto& [target, entries] : stack.impl->by_target) {
        for (const Entry& e : entries) {
            if (stack.files[e.file_idx].apply != apply) continue;
            if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
            out.push_back(target);
            break;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

void verify_all_applied(const Stack& stack, Apply apply,
                        const std::unordered_set<std::string>& applied, std::string_view context) {
    const auto expected = matched_targets(stack, apply);
    std::string missed;
    int miss_count = 0;
    for (const std::string& t : expected) {
        if (applied.contains(t)) continue;
        if (miss_count++ < 8) missed += " " + t;
    }
    SEPPIA_CHECK(miss_count == 0, std::string(context) + ": " + std::to_string(miss_count) +
                                      " matched LoRA target(s) were not folded:" + missed);
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
    std::size_t bytes = 0;
    for (const PlannedItem& p : plan_target(stack, apply, key)) {
        if (p.dora_elems > 0) {
            bytes += math::align_up(static_cast<std::size_t>(p.dora_elems) * sizeof(float),
                                    detail::k_align_bytes);
        }
        switch (p.kind) {
            case AdapterKind::lora:
                bytes += bf16_aligned_bytes(p.pad_rank, p.in_cols) +
                         bf16_aligned_bytes(p.out_rows, p.pad_rank);
                break;
            case AdapterKind::kron:
                bytes += bf16_aligned_bytes(p.r1, p.c1) + bf16_aligned_bytes(p.r2, p.c2);
                break;
            case AdapterKind::loha:
                bytes += bf16_aligned_bytes(p.out_rows, p.loha_r1) +
                         bf16_aligned_bytes(p.loha_r1, p.in_cols) +
                         bf16_aligned_bytes(p.out_rows, p.loha_r2) +
                         bf16_aligned_bytes(p.loha_r2, p.in_cols);
                break;
            case AdapterKind::diff:
                bytes += bf16_aligned_bytes(p.out_rows, p.in_cols);
                break;
        }
    }
    return bytes;
}

std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key,
                                       std::byte* host_dst, std::uintptr_t va_base) {
    const std::vector<PlannedItem> items = plan_target(stack, apply, key);
    if (items.empty()) return {};
    std::size_t off = 0;
    auto step = [&](std::size_t bytes) {
        const std::uintptr_t va = va_base + off;
        off += math::align_up(bytes, detail::k_align_bytes);
        return va;
    };
    return emit_planned(
        stack, items,
        [&](const std::vector<uint16_t>& vec) {
            const std::size_t bytes = vec.size() * sizeof(uint16_t);
            if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
            return reinterpret_cast<const uint16_t*>(step(bytes));
        },
        [&](const std::byte* raw, std::size_t bytes) {
            if (bytes > 0) std::memcpy(host_dst + off, raw, bytes);
            return reinterpret_cast<const uint16_t*>(step(bytes));
        },
        [&](const std::vector<float>& vec) {
            const std::size_t bytes = vec.size() * sizeof(float);
            if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
            return reinterpret_cast<const float*>(step(bytes));
        });
}

HostFactors read_host(const Stack& stack, Apply apply, std::string_view key) {
    HostFactors hf;
    const std::size_t bytes = factor_bytes(stack, apply, key);
    if (bytes == 0) return hf;
    hf.storage.resize(bytes);
    hf.items = read_factors_host(stack, apply, key, hf.storage.data(),
                                 reinterpret_cast<std::uintptr_t>(hf.storage.data()));
    return hf;
}

std::size_t moe_factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
    if (!stack.impl) return 0;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return 0;
    std::size_t bytes = 0;
    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || e.scale == 0.0f) continue;
        SEPPIA_CHECK(e.a_experts > 0 && e.b_experts > 0 && e.kind == AdapterKind::lora,
                     "lora::moe_factor_bytes: target is not a 3-D batched MoE LoRA");
        bytes += bf16_aligned_bytes(e.a_experts * e.rank, e.in_cols);
        bytes += bf16_aligned_bytes(e.b_experts * e.out_rows, e.rank);
    }
    return bytes;
}

std::vector<MoeFactors> read_moe_factors_host(const Stack& stack, Apply apply, std::string_view key,
                                              std::byte* host_dst, std::uintptr_t va_base) {
    std::vector<MoeFactors> out;
    if (!stack.impl) return out;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return out;

    std::size_t off = 0;
    auto emit_tensor = [&](const SourceFile& src, const std::string& name, int rows,
                           int cols) -> const uint16_t* {
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
        if (const std::byte* raw = src.raw_bf16_if_exact(name, rows, cols, false)) {
            if (bytes > 0) std::memcpy(host_dst + off, raw, bytes);
        } else {
            const std::vector<uint16_t> bf = src.read_bf16_2d(name, rows, cols, rows, cols, false);
            if (bytes > 0) std::memcpy(host_dst + off, bf.data(), bytes);
        }
        const std::uintptr_t va = va_base + off;
        off += math::align_up(bytes, detail::k_align_bytes);
        return reinterpret_cast<const uint16_t*>(va);
    };

    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || e.scale == 0.0f) continue;
        SEPPIA_CHECK(e.a_experts > 0 && e.b_experts > 0 && e.kind == AdapterKind::lora,
                     "lora::read_moe_factors_host: target is not a 3-D batched MoE LoRA");
        const SourceFile& src = stack.impl->sources[e.file_idx];
        const uint16_t* a = emit_tensor(src, e.t0, e.a_experts * e.rank, e.in_cols);
        const uint16_t* b = emit_tensor(src, e.t1, e.b_experts * e.out_rows, e.rank);
        out.push_back(MoeFactors{a, b, e.a_experts, e.b_experts, e.rank, e.out_rows, e.row_offset,
                                 e.scale});
    }
    return out;
}

void fold_bias(const Stack& stack, Apply apply, std::string_view key, std::span<float> host_bias) {
    if (!stack.impl) return;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return;
    for (const BiasEntry& b : it->second) {
        if (stack.files[b.file_idx].apply != apply || b.strength == 0.0f) continue;
        if (b.row_offset < 0 ||
            static_cast<std::size_t>(b.row_offset) + static_cast<std::size_t>(b.rows) >
                host_bias.size()) {
            throw std::out_of_range("lora fold_bias: diff_b slice exceeds host_bias");
        }
        std::vector<float> vals = stack.impl->sources[b.file_idx].read_f32(b.name);
        if (b.swap_halves) swap_halves_vec(vals, static_cast<std::size_t>(b.rows), 1, b.name);
        for (int i = 0; i < b.rows; ++i) {
            host_bias[static_cast<std::size_t>(b.row_offset + i)] +=
                b.strength * vals[static_cast<std::size_t>(i)];
        }
    }
}

uint64_t hash_files(uint64_t seed,
                    std::span<const std::pair<std::filesystem::path, float>> loras) noexcept {
    uint64_t h = seed;
    for (const auto& [lora_path, lora_scale] : loras) {
        h = math::fnv1a64(os::path_utf8(lora_path), h);
        h = math::fnv1a64(&lora_scale, sizeof(lora_scale), h);
        std::error_code ec;
        std::filesystem::path size_path = lora_path;
        if (std::filesystem::is_directory(lora_path, ec)) {
            size_path = lora_path / "adapter_model.safetensors";
        }
        const auto lora_file_bytes = std::filesystem::file_size(size_path, ec);
        h = math::hash_combine(h, ec ? 0u : static_cast<uint64_t>(lora_file_bytes));
    }
    return h;
}

}  // namespace seppia::lora
