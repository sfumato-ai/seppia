#include "lora/lora.h"
#include "lora/fold_layout.h"
#include "lora/stack_types.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/convert.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::lora {

using detail::BiasEntry;
using detail::DenseAdapter;
using detail::DiffNames;
using detail::KronNames;
using detail::LohaNames;
using detail::LoraNames;
using detail::Entry;
using detail::MoeAdapter;
using detail::SourceFile;

namespace {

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
    const DenseAdapter* entry = nullptr;
};

std::vector<uint16_t> pack_lora_a(const SourceFile& src, const DenseAdapter& e,
                                  const LoraNames& n, int pad_rank) {
    if (n.mid.empty()) {
        return src.read_bf16_2d(n.down, e.rank, e.in_cols, pad_rank, e.in_cols, false);
    }
    const auto a = src.read_f32(n.down);
    const auto m = src.read_f32(n.mid);
    const auto eff = matmul_f32(m.data(), e.rank, e.rank_in, a.data(), e.in_cols, false);
    return to_bf16_padded(eff, e.rank, e.in_cols, pad_rank, e.in_cols, false, n.down);
}

std::vector<uint16_t> pack_kron_w1(const SourceFile& src, const DenseAdapter& e,
                                   const KronNames& n, bool swap_now) {
    if (!n.w1.empty()) return src.read_bf16_2d(n.w1, e.r1, e.c1, e.r1, e.c1, swap_now);
    const auto a = src.read_f32(n.w1_a);
    const auto b = src.read_f32(n.w1_b);
    const int k = static_cast<int>(src.st->require(n.w1_a).shape[1]);
    const auto prod = matmul_f32(a.data(), e.r1, k, b.data(), e.c1, false);
    return to_bf16_padded(prod, e.r1, e.c1, e.r1, e.c1, swap_now, n.w1_a);
}

std::vector<uint16_t> pack_kron_w2(const SourceFile& src, const DenseAdapter& e,
                                   const KronNames& n) {
    if (!n.w2.empty()) return src.read_bf16_2d(n.w2, e.r2, e.c2, e.r2, e.c2, false);
    const auto a = src.read_f32(n.w2_a);
    const auto b = src.read_f32(n.w2_b);
    if (n.t2.empty()) {
        const int k = static_cast<int>(src.st->require(n.w2_a).shape[1]);
        const auto prod = matmul_f32(a.data(), e.r2, k, b.data(), e.c2, false);
        return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, n.w2_a);
    }
    const weights::safetensors::TensorInfo& vt = src.st->require(n.t2);
    const int ra = static_cast<int>(vt.shape[0]);
    const int rb = static_cast<int>(vt.shape[1]);
    const auto t = src.read_f32(n.t2);
    const auto at = matmul_f32(a.data(), e.r2, ra, t.data(), rb, true);
    const auto prod = matmul_f32(at.data(), e.r2, rb, b.data(), e.c2, false);
    return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, n.t2);
}

std::vector<uint16_t> pack_loha_wa(const SourceFile& src, const std::string& wa_name,
                                   const std::string& t_name, int out_rows, int rank,
                                   bool swap_halves) {
    if (t_name.empty()) {
        return src.read_bf16_2d(wa_name, out_rows, rank, out_rows, rank, swap_halves);
    }
    const weights::safetensors::TensorInfo& vt = src.st->require(t_name);
    const auto wa = src.read_f32(wa_name);
    const auto t = src.read_f32(t_name);
    const auto eff = matmul_f32(wa.data(), out_rows, static_cast<int>(vt.shape[0]), t.data(),
                                static_cast<int>(vt.shape[1]), true);
    return to_bf16_padded(eff, out_rows, static_cast<int>(vt.shape[1]), out_rows,
                          static_cast<int>(vt.shape[1]), swap_halves, wa_name);
}

std::vector<float> read_dora(const SourceFile& src, const DenseAdapter& e) {
    std::vector<float> d = src.read_f32(e.dora_name);
    if (!e.dora_input_axis && e.swap_up_halves) {
        swap_halves_vec(d, static_cast<std::size_t>(e.out_rows), 1, e.dora_name);
    }
    return d;
}

bool tensor_is_all_zero(const SourceFile& src, std::string_view name) {
    std::optional<weights::Storage> storage;
    const std::byte* data = nullptr;
    std::size_t bytes = 0;
    if (src.gf) {
        const weights::gguf::TensorInfo& t = src.gf->require(name);
        storage = t.storage;
        data = t.data;
        bytes = t.bytes;
    } else {
        const weights::safetensors::TensorInfo& t = src.st->require(name);
        storage = t.storage;
        data = t.data;
        bytes = t.bytes;
    }
    if (bytes == 0) return true;
    if (data != nullptr && storage == weights::Storage::f32 && (bytes % sizeof(uint32_t)) == 0) {
        const std::size_t count = bytes / sizeof(uint32_t);
        for (std::size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, data + i * sizeof(uint32_t), sizeof(uint32_t));
            if ((bits & 0x7FFFFFFFu) != 0u) return false;
        }
        return true;
    }
    if (data != nullptr &&
        (storage == weights::Storage::f16 || storage == weights::Storage::bf16) &&
        (bytes % sizeof(uint16_t)) == 0) {
        const std::size_t count = bytes / sizeof(uint16_t);
        for (std::size_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, data + i * sizeof(uint16_t), sizeof(uint16_t));
            if ((bits & 0x7FFFu) != 0u) return false;
        }
        return true;
    }
    for (float v : src.read_f32(name)) {
        if (v != 0.0f || std::isnan(v)) return false;
    }
    return true;
}

bool is_zero_delta_dense(const SourceFile& src, const DenseAdapter& e) {
    if (!e.dora_name.empty()) return false;
    switch (e.kind) {
        case AdapterKind::lora: {
            const auto& n = std::get<LoraNames>(e.names);
            return tensor_is_all_zero(src, n.down) || tensor_is_all_zero(src, n.up) ||
                   (!n.mid.empty() && tensor_is_all_zero(src, n.mid));
        }
        case AdapterKind::kron: {
            const auto& n = std::get<KronNames>(e.names);
            const bool w1_zero = !n.w1.empty()
                                     ? tensor_is_all_zero(src, n.w1)
                                     : (tensor_is_all_zero(src, n.w1_a) ||
                                        tensor_is_all_zero(src, n.w1_b));
            if (w1_zero) return true;
            return !n.w2.empty()
                       ? tensor_is_all_zero(src, n.w2)
                       : (tensor_is_all_zero(src, n.w2_a) || tensor_is_all_zero(src, n.w2_b) ||
                          (!n.t2.empty() && tensor_is_all_zero(src, n.t2)));
        }
        case AdapterKind::loha: {
            const auto& n = std::get<LohaNames>(e.names);
            const bool b1_zero = tensor_is_all_zero(src, n.w1_a) ||
                                 tensor_is_all_zero(src, n.w1_b) ||
                                 (!n.t1.empty() && tensor_is_all_zero(src, n.t1));
            if (!b1_zero) return false;
            return tensor_is_all_zero(src, n.w2_a) || tensor_is_all_zero(src, n.w2_b) ||
                   (!n.t2.empty() && tensor_is_all_zero(src, n.t2));
        }
        case AdapterKind::diff:
            return tensor_is_all_zero(src, std::get<DiffNames>(e.names).delta);
    }
    return false;
}

bool is_active_entry(const Entry& entry) noexcept {
    if (const auto* d = std::get_if<DenseAdapter>(&entry)) {
        return d->strength != 0.0f && (!d->dora_name.empty() || d->scale != 0.0f);
    }
    const auto& m = std::get<MoeAdapter>(entry);
    return m.strength != 0.0f && m.scale != 0.0f;
}

}  // namespace

namespace detail {

const std::byte* SourceFile::raw_bf16_if_exact(std::string_view name, int dr, int dc,
                                               bool swap_halves) const {
    if (swap_halves) return nullptr;
    const std::size_t need =
        static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc) * sizeof(uint16_t);
    if (gf) {
        const weights::gguf::TensorInfo& t = gf->require(name);
        if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
        const std::span<const int64_t> ne = weights::squeeze_trailing_ones(t.ne, 1);
        if (ne.size() == 2 && ne[0] == dc && ne[1] == dr) return t.data;
        if (ne.size() == 3 && ne[0] == dc && ne[1] * ne[2] == static_cast<int64_t>(dr)) {
            return t.data;
        }
        if (ne.size() == 1 && dr == 1 && ne[0] == dc) return t.data;
        return nullptr;
    }
    const weights::safetensors::TensorInfo& t = st->require(name);
    if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
    if (t.shape.size() == 2 && t.shape[0] == dr && t.shape[1] == dc) return t.data;
    if (t.shape.size() == 3 && t.shape[0] * t.shape[1] == static_cast<int64_t>(dr) &&
        t.shape[2] == dc) {
        return t.data;
    }
    return nullptr;
}

std::vector<uint16_t> SourceFile::read_bf16_2d(std::string_view name, int sr, int sc, int dr,
                                               int dc, bool swap_halves) const {
    const auto sru = static_cast<std::size_t>(sr);
    const auto scu = static_cast<std::size_t>(sc);
    const auto dru = static_cast<std::size_t>(dr);
    const auto dcu = static_cast<std::size_t>(dc);
    std::vector<uint16_t> out(dru * dcu, 0u);

    const std::byte* raw_bf = nullptr;
    if (gf) {
        const weights::gguf::TensorInfo& t = gf->require(name);
        if (t.storage == weights::Storage::bf16 && t.bytes == sru * scu * sizeof(uint16_t)) {
            raw_bf = t.data;
        }
    } else {
        const weights::safetensors::TensorInfo& t = st->require(name);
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

}  // namespace detail

struct Stack::Impl {
    struct Target {
        Linear linear;
        std::vector<Entry> entries;
    };
    std::vector<SourceFile> sources;
    std::unordered_map<std::string, Target> by_target;
    std::unordered_map<std::string, std::vector<BiasEntry>> bias_by_target;
};

Stack::Stack() : impl(std::make_unique<Impl>()) {}
Stack::~Stack() = default;
Stack::Stack(Stack&&) noexcept = default;
Stack& Stack::operator=(Stack&&) noexcept = default;

namespace {

std::vector<PlannedItem> plan_target(const Stack& stack, std::string_view key) {
    std::vector<PlannedItem> out;
    if (!stack.impl) return out;
    const std::string bare(strip_prefixes(key));
    const auto it = stack.impl->by_target.find(bare);
    if (it == stack.impl->by_target.end()) return out;

    for (const Entry& entry : it->second.entries) {
        const auto* ep = std::get_if<DenseAdapter>(&entry);
        if (ep == nullptr) continue;
        const DenseAdapter& e = *ep;
        if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
        const int pad_r =
            (e.kind == AdapterKind::lora && (e.in_cols % 8) == 0)
                ? checked::narrow<int>(checked::align_up(e.rank, 8))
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

struct FactorPack {
    Bump cursor = Bump::measure();
    std::uintptr_t base = 0;

    std::size_t bytes() const { return cursor.used_bytes(detail::k_align_bytes); }

    template <class T, class Build>
    const T* put(std::size_t count, Build build, const std::byte* raw = nullptr) {
        const auto offset = bytes();
        auto* dst = cursor.alloc<T>(count, detail::k_align_bytes);
        if (!dst) return nullptr;
        const auto address = checked::add(base, offset);
        if (raw) {
            std::memcpy(dst, raw, checked::mul(count, sizeof(T)));
        } else {
            const auto values = build();
            SEPPIA_CHECK(values.size() == count, "LoRA factor shape changed during packing");
            std::memcpy(dst, values.data(), checked::mul(count, sizeof(T)));
        }
        return reinterpret_cast<const T*>(address);
    }

    const uint16_t* view(const SourceFile& src, const std::string& name, int sr, int sc, int dr,
                         int dc, bool swap_halves) {
        const auto* raw = cursor.base ? src.raw_bf16_if_exact(name, dr, dc, swap_halves) : nullptr;
        return put<uint16_t>(checked::mul(dr, dc), [&] {
            return src.read_bf16_2d(name, sr, sc, dr, dc, swap_halves);
        }, raw);
    }
};

std::vector<Factors> pack_dense(const Stack& stack, const std::vector<PlannedItem>& items,
                                FactorPack& pack) {
    std::vector<Factors> out;
    out.reserve(items.size());
    for (const PlannedItem& p : items) {
        const DenseAdapter& e = *p.entry;
        const SourceFile& src = stack.impl->sources[e.file_idx];
        const float* dora_ptr = p.dora_elems > 0
            ? pack.put<float>(p.dora_elems, [&] { return read_dora(src, e); }) : nullptr;
        const FactorMeta meta{
            .out_rows = p.out_rows,
            .row_offset = p.row_offset,
            .scale = p.scale,
            .alpha_scale = p.alpha_scale,
            .strength = p.strength,
            .dora_scale = dora_ptr,
            .dora_input_axis = p.dora_input_axis,
        };
        switch (p.kind) {
            case AdapterKind::lora: {
                const auto& n = std::get<LoraNames>(e.names);
                const uint16_t* a =
                    n.mid.empty()
                        ? pack.view(src, n.down, e.rank, p.in_cols, p.pad_rank, p.in_cols, false)
                        : pack.put<uint16_t>(checked::mul(p.pad_rank, p.in_cols), [&] {
                              return pack_lora_a(src, e, n, p.pad_rank);
                          });
                const uint16_t* b = pack.view(src, n.up, p.out_rows, e.rank, p.out_rows,
                                              p.pad_rank, e.swap_up_halves);
                out.push_back(Factors::make_lora({a, b, p.pad_rank}, meta));
                break;
            }
            case AdapterKind::kron: {
                const auto& n = std::get<KronNames>(e.names);
                const bool swap_w1 = e.swap_up_halves && (e.r1 % 2 == 0);
                const uint16_t* w1 =
                    !n.w1.empty() ? pack.view(src, n.w1, e.r1, e.c1, e.r1, e.c1, swap_w1)
                                  : pack.put<uint16_t>(checked::mul(e.r1, e.c1), [&] {
                                        return pack_kron_w1(src, e, n, swap_w1);
                                    });
                const uint16_t* w2 =
                    !n.w2.empty() ? pack.view(src, n.w2, e.r2, e.c2, e.r2, e.c2, false)
                                  : pack.put<uint16_t>(checked::mul(e.r2, e.c2), [&] {
                                        return pack_kron_w2(src, e, n);
                                    });
                out.push_back(Factors::make_kron(
                    {w1, w2, e.r1, e.c1, e.r2, e.c2, p.swap_kron_halves}, meta));
                break;
            }
            case AdapterKind::loha: {
                const auto& n = std::get<LohaNames>(e.names);
                const uint16_t* w1_a =
                    n.t1.empty() ? pack.view(src, n.w1_a, p.out_rows, p.loha_r1, p.out_rows,
                                             p.loha_r1, e.swap_up_halves)
                                 : pack.put<uint16_t>(checked::mul(p.out_rows, p.loha_r1), [&] {
                                       return pack_loha_wa(src, n.w1_a, n.t1, p.out_rows,
                                                           p.loha_r1, e.swap_up_halves);
                                   });
                const uint16_t* w1_b =
                    pack.view(src, n.w1_b, p.loha_r1, p.in_cols, p.loha_r1, p.in_cols, false);
                const uint16_t* w2_a =
                    n.t2.empty() ? pack.view(src, n.w2_a, p.out_rows, p.loha_r2, p.out_rows,
                                             p.loha_r2, e.swap_up_halves)
                                 : pack.put<uint16_t>(checked::mul(p.out_rows, p.loha_r2), [&] {
                                       return pack_loha_wa(src, n.w2_a, n.t2, p.out_rows,
                                                           p.loha_r2, e.swap_up_halves);
                                   });
                const uint16_t* w2_b =
                    pack.view(src, n.w2_b, p.loha_r2, p.in_cols, p.loha_r2, p.in_cols, false);
                out.push_back(
                    Factors::make_loha({w1_a, w1_b, w2_a, w2_b, p.loha_r1, p.loha_r2}, meta));
                break;
            }
            case AdapterKind::diff: {
                const auto& n = std::get<DiffNames>(e.names);
                const uint16_t* delta = pack.view(src, n.delta, p.out_rows, p.in_cols, p.out_rows,
                                                  p.in_cols, e.swap_up_halves);
                out.push_back(Factors::make_diff({delta}, meta));
                break;
            }
        }
    }
    return out;
}

HostFactors pack_host(const Stack& stack, const std::vector<PlannedItem>& items) {
    HostFactors hf;
    FactorPack measured;
    pack_dense(stack, items, measured);
    if (measured.bytes() == 0) return hf;
    hf.storage.resize(measured.bytes());
    FactorPack target{Bump::over(hf.storage.data(), hf.storage.size()),
                      reinterpret_cast<std::uintptr_t>(hf.storage.data())};
    hf.items = pack_dense(stack, items, target);
    return hf;
}

std::vector<MoeFactors> pack_experts(const Stack& stack, std::string_view key, FactorPack& pack) {
    std::vector<MoeFactors> out;
    if (!stack.impl) return out;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return out;
    for (const Entry& entry : it->second.entries) {
        const auto* ep = std::get_if<MoeAdapter>(&entry);
        SEPPIA_CHECK(ep != nullptr, "LoRA target is not a 3-D batched expert projection");
        const MoeAdapter& e = *ep;
        if (e.strength == 0.0f || e.scale == 0.0f) continue;
        const auto& src = stack.impl->sources[e.file_idx];
        const int a_rows = checked::narrow<int>(checked::mul(e.a_experts, e.rank));
        const int b_rows = checked::narrow<int>(checked::mul(e.b_experts, e.out_rows));
        const auto* a = pack.view(src, e.t_down, a_rows, e.in_cols, a_rows, e.in_cols, false);
        const auto* b = pack.view(src, e.t_up, b_rows, e.rank, b_rows, e.rank, false);
        out.push_back({a, b, e.a_experts, e.b_experts, e.rank, e.out_rows, e.row_offset, e.scale});
    }
    return out;
}

}  // namespace

Stack open(std::span<const File> files, std::span<const Linear> linears,
           const AliasTable* aliases, bool is_dynamic) {
    Stack stack;
    stack.is_dynamic = is_dynamic;
    stack.files.assign(files.begin(), files.end());
    stack.stats.resize(files.size());
    stack.impl->sources.reserve(files.size());

    const auto by_key = detail::index_linears(linears);

    for (std::size_t file_idx = 0; file_idx < files.size(); ++file_idx) {
        const File& file = files[file_idx];
        if (!std::isfinite(file.strength)) {
            throw std::runtime_error(os::path_utf8(file.path) + ": non-finite LoRA strength");
        }
        detail::ParsedAdapter parsed =
            detail::parse_adapter_file(file_idx, file, by_key, aliases, is_dynamic);
        for (auto& [target, entry] : parsed.entries) {
            auto* d = std::get_if<DenseAdapter>(&entry);
            SEPPIA_CHECK(!is_dynamic || (d && d->kind == AdapterKind::lora && d->dora_name.empty()),
                         "dynamic LoRA must be plain LoRA: " + target);
            if (d) {
                if (d->dora_name.empty() && d->scale != 0.0f &&
                    is_zero_delta_dense(parsed.source, *d)) {
                    d->scale = 0.0f;
                }
            } else {
                auto& m = std::get<MoeAdapter>(entry);
                if (m.scale != 0.0f &&
                    (tensor_is_all_zero(parsed.source, m.t_down) ||
                     tensor_is_all_zero(parsed.source, m.t_up))) {
                    m.scale = 0.0f;
                }
            }
            auto& dst = stack.impl->by_target[target];
            if (dst.entries.empty()) dst.linear = *by_key.at(target);
            dst.entries.push_back(std::move(entry));
        }
        for (auto& [target, bias] : parsed.bias_entries) {
            stack.impl->bias_by_target[target].push_back(std::move(bias));
        }
        stack.impl->sources.push_back(std::move(parsed.source));
        stack.stats[file_idx] = std::move(parsed.stats);
        const FileStats& st = stack.stats[file_idx];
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
                          os::path_utf8(parsed.resolved_path.filename()).c_str(),
                          st.matched_adapters, st.skipped_tensors, pct,
                          detail::join_samples(st.skipped_samples).c_str());
            log::info(msg);
        }
    }
    return stack;
}

FactorLayout factor_layout(const Stack& stack) {
    FactorLayout layout;
    if (!stack.impl) return layout;
    for (const auto& [target, group] : stack.impl->by_target) {
        if (std::holds_alternative<MoeAdapter>(group.entries.front())) {
            const std::size_t bytes = moe_factor_bytes(stack, target);
            layout.resident_bytes = checked::add(layout.resident_bytes, bytes);
            if (bytes > 0) layout.has_moe_adapters = true;
        } else if (stack.is_dynamic) {
            for (const PlannedItem& item : plan_target(stack, target)) {
                const auto elems = checked::mul(
                    item.pad_rank, checked::add(group.linear.rows, group.linear.cols));
                layout.resident_bytes =
                    checked::add(layout.resident_bytes, checked::mul(elems, sizeof(uint16_t)));
            }
        } else {
            layout.stage_bytes = std::max(layout.stage_bytes, factor_bytes(stack, target));
        }
    }
    return layout;
}

const Linear* active_linear(const Stack& stack, std::string_view key) noexcept {
    if (!stack.impl) return nullptr;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return nullptr;
    for (const Entry& e : it->second.entries) {
        if (is_active_entry(e)) return &it->second.linear;
    }
    return nullptr;
}

bool has_bias_entries(const Stack& stack, std::string_view key) noexcept {
    if (!stack.impl) return false;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return false;
    for (const BiasEntry& b : it->second) {
        if (b.strength != 0.0f) return true;
    }
    return false;
}

std::vector<std::string> matched_targets(const Stack& stack) {
    std::vector<std::string> out;
    if (!stack.impl) return out;
    for (const auto& [target, group] : stack.impl->by_target) {
        for (const Entry& e : group.entries) {
            if (is_active_entry(e)) {
                out.push_back(target);
                break;
            }
        }
    }
    for (const auto& [target, entries] : stack.impl->bias_by_target) {
        for (const BiasEntry& b : entries) {
            if (b.strength != 0.0f) {
                out.push_back(target);
                break;
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void verify_all_applied(const Stack& stack, const std::unordered_set<std::string>& applied,
                        std::string_view context) {
    const auto expected = matched_targets(stack);
    std::string missed;
    int miss_count = 0;
    for (const std::string& t : expected) {
        if (applied.contains(t)) continue;
        if (miss_count++ < 8) missed += " " + t;
    }
    SEPPIA_CHECK(miss_count == 0, std::string(context) + ": " + std::to_string(miss_count) +
                                      " matched LoRA target(s) were not applied:" + missed);
}

FoldLayout fold_layout(const Stack& stack, std::string_view key, std::size_t supplied_scratch) {
    const auto items = plan_target(stack, key);
    FoldWorkspace workspace;
    for (const auto& item : items) {
        workspace.include(item.kind, item.out_rows, item.in_cols,
                          item.dora_elems != 0 && item.dora_input_axis);
    }
    FactorPack pack;
    pack_dense(stack, items, pack);
    return {pack.bytes(), workspace.bytes(supplied_scratch)};
}

std::size_t factor_bytes(const Stack& stack, std::string_view key) {
    return fold_layout(stack, key).factor_bytes;
}

std::vector<Factors> read_factors_host(const Stack& stack, std::string_view key,
                                       std::byte* host_dst, std::uintptr_t va_base) {
    const auto items = plan_target(stack, key);
    if (items.empty()) return {};
    FactorPack measured;
    pack_dense(stack, items, measured);
    FactorPack target{Bump::over(host_dst, measured.bytes()), va_base};
    return pack_dense(stack, items, target);
}

HostFactors read_host(const Stack& stack, std::string_view key) {
    return pack_host(stack, plan_target(stack, key));
}

HostLowRank read_low_rank(const Stack& stack, std::size_t file_idx, std::string_view key, int rows) {
    HostLowRank out;
    auto items = plan_target(stack, key);
    std::erase_if(items, [&](const PlannedItem& item) { return item.entry->file_idx != file_idx; });
    const HostFactors factors = pack_host(stack, items);
    for (const Factors& f : factors.items) {
        SEPPIA_CHECK(f.row_offset >= 0 && f.out_rows <= rows - f.row_offset,
                     "dynamic LoRA rows are outside the base matrix: " + std::string(key));
        out.rank += f.lora.rank;
    }
    if (out.rank == 0) return out;
    const auto cols = static_cast<std::size_t>(items.front().in_cols);
    const auto rank = static_cast<std::size_t>(out.rank);
    out.up.resize(checked::mul(rows, rank));
    std::size_t rank_begin = 0;
    for (const Factors& f : factors.items) {
        const auto item_rank = static_cast<std::size_t>(f.lora.rank);
        for (std::size_t i = 0; i < item_rank * cols; ++i) {
            out.down.push_back(bf16_to_f32(f.lora.a[i]));
        }
        for (std::size_t row = 0; row < static_cast<std::size_t>(f.out_rows); ++row) {
            const std::size_t dst = (static_cast<std::size_t>(f.row_offset) + row) * rank + rank_begin;
            for (std::size_t r = 0; r < item_rank; ++r) {
                out.up[dst + r] = bf16_to_f32(f.lora.b[row * item_rank + r]) * f.scale;
            }
        }
        rank_begin += item_rank;
    }
    return out;
}

std::size_t moe_factor_bytes(const Stack& stack, std::string_view key) {
    FactorPack pack;
    pack_experts(stack, key, pack);
    return pack.bytes();
}

std::vector<MoeFactors> read_moe_factors_host(const Stack& stack, std::string_view key,
                                              std::byte* host_dst, std::uintptr_t va_base) {
    const auto bytes = moe_factor_bytes(stack, key);
    if (bytes == 0) return {};
    FactorPack target{Bump::over(host_dst, bytes), va_base};
    return pack_experts(stack, key, target);
}

void fold_bias(const Stack& stack, std::string_view key, std::span<float> host_bias) {
    if (!stack.impl) return;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return;
    for (const BiasEntry& b : it->second) {
        if (b.strength == 0.0f) continue;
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

uint64_t hash_file_contents(uint64_t h, const std::filesystem::path& file_path) noexcept {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(file_path, ec);
    h = math::hash_combine(h, ec ? 0u : static_cast<uint64_t>(sz));
    try {
        std::ifstream in(file_path, std::ios::binary);
        if (in.is_open()) {
            math::Checksum64 cs(h);
            std::array<char, 16384> buf{};
            while (in.read(buf.data(), static_cast<std::streamsize>(buf.size())) ||
                   in.gcount() > 0) {
                cs.update(buf.data(), static_cast<std::size_t>(in.gcount()));
            }
            h = cs.finish();
        }
    } catch (...) {
    }
    return h;
}

uint64_t hash_files(uint64_t seed, std::span<const File> loras) noexcept {
    constexpr uint64_t k_lora_fingerprint_version = 2u;
    uint64_t h = seed;
    bool has_active = false;
    for (const File& f : loras) {
        if (f.strength == 0.0f) continue;
        if (!has_active) {
            h = math::hash_combine(h, k_lora_fingerprint_version);
            has_active = true;
        }
        h = math::fnv1a64(os::path_utf8(f.path), h);
        h = math::fnv1a64(&f.strength, sizeof(f.strength), h);
        std::error_code ec;
        std::filesystem::path content_path = f.path;
        if (std::filesystem::is_directory(f.path, ec)) {
            content_path = f.path / "adapter_model.safetensors";
        }
        h = hash_file_contents(h, content_path);
        const std::filesystem::path cfg_path =
            content_path.parent_path() / "adapter_config.json";
        ec.clear();
        if (std::filesystem::is_regular_file(cfg_path, ec) && !ec) {
            h = math::hash_combine(h, 1u);
            h = hash_file_contents(h, cfg_path);
        } else {
            h = math::hash_combine(h, 0u);
        }
    }
    return h;
}

}  // namespace seppia::lora
