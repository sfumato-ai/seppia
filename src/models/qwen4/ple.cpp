#include "core/os.h"
#include "models/qwen4/ple.h"

#include "core/check.h"
#include "weights/io/gguf.h"
#include "core/math.h"
#include "weights/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_prime_stride = 10007ULL;

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const weights::checkpoint::Bundle& bundle, std::string_view name) {
    const weights::checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

constexpr uint64_t k_max_ple_row_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

uint64_t validate_and_apply_ple_heads(std::span<const uint64_t> offs, std::span<const uint64_t> vocs,
                                      PleParams& p, std::optional<uint64_t> table_rows) {
    if (offs.size() < static_cast<std::size_t>(p.n_heads) ||
        vocs.size() < static_cast<std::size_t>(p.n_heads)) {
        throw std::runtime_error("ple: head_offsets/head_vocab_sizes shorter than n_heads");
    }
    uint64_t max_end = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        const uint64_t o = offs[static_cast<std::size_t>(h)];
        const uint64_t v = vocs[static_cast<std::size_t>(h)];
        if (v == 0 || v > k_max_ple_row_i32 || o > k_max_ple_row_i32 - v) {
            throw std::runtime_error("ple: invalid head offset/vocab_size in bundle");
        }
        const uint64_t end = o + v;
        if (table_rows.has_value() && end > *table_rows) {
            throw std::runtime_error("ple: head range exceeds PLE table rows");
        }
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(o);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(v);
        max_end = std::max(max_end, end);
    }
    return max_end;
}

void validate_ple_params_against_rows(const PleParams& params, uint64_t rows) {
    const int n = std::min(params.n_heads, k_max_ple_heads);
    const bool any_head = std::any_of(params.head_vocab_sizes.begin(), params.head_vocab_sizes.begin() + n,
                                      [](uint32_t v) { return v != 0; }) ||
                          std::any_of(params.head_offsets.begin(), params.head_offsets.begin() + n,
                                      [](uint32_t o) { return o != 0; });
    if (!any_head) return;
    for (int h = 0; h < n; ++h) {
        const uint64_t v = params.head_vocab_sizes[static_cast<std::size_t>(h)];
        const uint64_t o = params.head_offsets[static_cast<std::size_t>(h)];
        if (v == 0 || v > k_max_ple_row_i32 || o > k_max_ple_row_i32 - v || o + v > rows) {
            throw std::runtime_error("ple: head offset/vocab_size out of table bounds");
        }
    }
}

}  // namespace

PleTableSource PleTableSource::find(const weights::checkpoint::Bundle& bundle, int layer_idx) {
    PleTableSource src;
    auto append = [&](const weights::checkpoint::TensorInfo* t) {
        SEPPIA_CHECK(src.shards.empty() || t->storage == src.shards.front()->storage,
                     "ple: mixed shard storage");
        SEPPIA_CHECK(t->bytes <= std::numeric_limits<std::size_t>::max() - src.bytes,
                     "ple: table size overflow");
        src.shards.push_back(t);
        src.bytes += t->bytes;
    };
    if (const auto* gg = bundle.find("per_layer_token_embd.weight")) {
        append(gg);
        src.scale = bundle.find("per_layer_token_embd.scale");
        return src;
    }
    const auto layer = std::to_string(layer_idx >= 0 ? layer_idx : k_ple_layer);
    for (const auto& prefix : {"model.language_model.layers." + layer +
                                   ".ple.ple_embedding.ngram_embedding.",
                               "model.layers." + layer + ".ple.ple_embedding.ngram_embedding."}) {
        if (const auto* single = bundle.find(prefix + "weight")) {
            append(single);
        } else {
            for (std::size_t i = 0;; ++i) {
                const auto* t = bundle.find(prefix + "shard_" + std::to_string(i) + ".weight");
                if (!t) break;
                append(t);
            }
        }
        if (!src.shards.empty()) {
            src.scale = bundle.find(prefix + "weight_scale");
            break;
        }
    }
    return src;
}

std::optional<uint64_t> PleTableSource::rows(int head_dim) const {
    if (shards.empty() || head_dim <= 0) return std::nullopt;
    const auto stride = storage_row_bytes(shards.front()->storage, head_dim);
    for (const auto* shard : shards) {
        if (!stride || shard->bytes % stride) return std::nullopt;
    }
    return bytes / stride;
}

PleParams PleParams::dimensions(const ModelConfig& cfg) {
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.heads_per_ngram > 0 && p.heads_per_ngram <= k_max_ple_heads / (p.ngram_size - 1),
                 "ple: invalid n_heads");
    p.n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.n_heads > 0 ? (p.embed_dim / p.n_heads) : k_ple_head_dim;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;

    return p;
}

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    PleParams p = dimensions(cfg);

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (math::splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    uint64_t prime = base_vocab - 1;
    for (int skip = 0; skip < ple_index * p.n_heads; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const weights::checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    const std::optional<uint64_t> table_rows =
        PleTableSource::find(bundle, p.layer_idx).rows(p.head_dim);
    auto read_gguf_ple = [&](const weights::gguf::File* gf) -> bool {
        if (gf == nullptr) return false;
        const weights::gguf::File& f = *gf;
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        const auto mults = weights::gguf_u64_array(f, pfx + "ple.layer_multipliers");
        const auto offs = weights::gguf_u64_array(f, pfx + "ple.head_offsets");
        const auto vocs = weights::gguf_u64_array(f, pfx + "ple.head_vocab_sizes");
        if (mults.empty() && offs.empty() && vocs.empty()) return false;
        if (mults.size() >= static_cast<std::size_t>(p.ngram_size)) {
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (!offs.empty() || !vocs.empty()) {
            p.total_rows = validate_and_apply_ple_heads(offs, vocs, p, table_rows);
        }
        return true;
    };
    const weights::gguf::File* const gf_ple = bundle.gguf_of("per_layer_token_embd.weight");
    const weights::gguf::File* const gf_main = bundle.gguf();
    if (read_gguf_ple(gf_ple)) return p;
    if (gf_main != gf_ple && read_gguf_ple(gf_main)) return p;
    if (gf_ple != nullptr || gf_main != nullptr) return p;

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        if (!bundle.contains(base + "layer_multipliers")) continue;
        const auto mults = read_u64_tensor(bundle, base + "layer_multipliers");
        const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets");
        const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes");
        for (int i = 0; i < p.ngram_size && i < static_cast<int>(mults.size()); ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
        }
        p.total_rows = validate_and_apply_ple_heads(offs, vocs, p, table_rows);
        break;
    }
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows,
                 std::span<const int8_t> tree_parents) noexcept {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    if (n_tokens <= 0 || n_heads <= 0 || n_heads > k_max_ple_heads || per_gram <= 0 ||
        n_gram < 2 || n_gram > k_max_ple_ngram) return;
    const uint64_t limit = std::min<uint64_t>(params.total_rows, k_max_ple_row_i32);
    if (limit == 0) {
        const std::size_t fill_n =
            std::min(out_rows.size(), static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(n_heads));
        std::fill_n(out_rows.data(), fill_n, int32_t{0});
        return;
    }
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());
    const bool use_tree = !tree_parents.empty();

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        int node = i;
        int prev_back = 0;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (node >= 0) {
                    if (use_tree) {
                        const int p = static_cast<int>(tree_parents[static_cast<std::size_t>(node)]);
                        node = (p >= 0 && p < n_tokens && p != node) ? p : -1;
                    } else {
                        --node;
                    }
                }
                if (node >= 0) {
                    t = tokens[static_cast<std::size_t>(node)];
                } else {
                    ++prev_back;
                    const int prev_idx = n_prev - prev_back;
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                if (h >= n_heads) break;
                const uint64_t vocab = params.head_vocab_sizes[static_cast<std::size_t>(h)];
                const uint64_t off = params.head_offsets[static_cast<std::size_t>(h)];
                uint64_t row = 0;
                if (vocab > 0) {
                    const uint64_t bucket = mixed % vocab;
                    row = (off <= limit && bucket < limit - off)
                              ? (off + bucket)
                              : ((off % limit + bucket % limit) % limit);
                } else {
                    row = mixed % limit;
                }
                out_rows[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_heads) +
                         static_cast<std::size_t>(h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    const auto rb = weights::storage_bytes(storage, static_cast<std::size_t>(cols));
    SEPPIA_CHECK(rb.has_value(), "ple: row cols incompatible with PLE table storage");
    return *rb;
}

PleIoMode select_ple_host_io_mode(std::size_t table_bytes,
                                  std::optional<std::size_t> avail_ram_bytes) noexcept {
    return weights::pick_host_table_io_mode(table_bytes, avail_ram_bytes);
}

std::size_t select_ple_cache_bytes(std::size_t table_bytes, std::optional<std::size_t> requested,
                                   std::optional<std::size_t> avail_ram_bytes) {
    return weights::plan_host_table_cache_bytes(table_bytes, requested, "ple_cache_clamped",
                                                  "qwen4", avail_ram_bytes);
}

void PleStagingRing::reset() noexcept {
    slots_ = {};
    active_slot_ = 0;
    prefetch_slot_ = 0;
}

void PleStagingRing::mark_tree_spec_d2h_queued(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].tree_spec_d2h_pending = true;
}

bool PleStagingRing::has_tree_spec_d2h_pending(int slot_idx) const noexcept {
    return slots_[static_cast<std::size_t>(slot_idx & 1)].tree_spec_d2h_pending;
}

void PleStagingRing::mark_tree_spec_d2h_ready(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].tree_spec_d2h_pending = false;
}

void PleStagingRing::mark_host_in_flight(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].host_in_flight = true;
}

bool PleStagingRing::is_host_in_flight(int slot_idx) const noexcept {
    return slots_[static_cast<std::size_t>(slot_idx & 1)].host_in_flight;
}

void PleStagingRing::mark_host_done(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].host_in_flight = false;
}

void PleStagingRing::mark_dev_in_use(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].dev_in_use = true;
}

bool PleStagingRing::is_dev_in_use(int slot_idx) const noexcept {
    return slots_[static_cast<std::size_t>(slot_idx & 1)].dev_in_use;
}

void PleStagingRing::mark_dev_consumed(int slot_idx) noexcept {
    slots_[static_cast<std::size_t>(slot_idx & 1)].dev_in_use = false;
}

void PleStagingRing::activate_slot(int slot_idx, int tree_rows, int unique_rows,
                                   bool deduped) noexcept {
    const int s = slot_idx & 1;
    active_slot_ = s;
    auto& st = slots_[static_cast<std::size_t>(s)];
    st.staged_tree_rows = tree_rows;
    st.staged_unique_rows = unique_rows;
    st.staged_deduped = deduped;
}

void start_ple_prefault(weights::HostTable& table, std::optional<std::size_t> avail_ram_bytes) {
    table.start_prefault(env::flag("SEPPIA_PLE_PREFAULT"), avail_ram_bytes);
}

bool load_ple_table(PleTable& out, const PleParams& params, const weights::checkpoint::Bundle& bundle,
                    bool auto_prefault) {
    out.host.reset();
    out.params = params;
    out.fp8_scale = 1.0f;

    const auto source = PleTableSource::find(bundle, params.layer_idx);
    if (source.shards.empty()) return false;
    SEPPIA_CHECK(source.rows(params.head_dim), "ple: table byte size mismatch");
    out.storage = source.shards.front()->storage;
    const auto stride = storage_row_bytes(out.storage, params.head_dim);
    out.host.set_row_bytes(stride);
    for (const auto* shard : source.shards) {
        out.host.append_mapped_shard(shard->file_path, shard->file_offset, shard->bytes / stride);
    }
    validate_ple_params_against_rows(out.params, out.host.total_rows());
    if (source.scale) {
        const auto scale = bundle.read_f32(source.scale->name);
        SEPPIA_CHECK(!scale.empty() && std::isfinite(scale[0]) && scale[0] > 0.0f,
                     "ple: invalid table scale");
        out.fp8_scale = scale[0];
    } else {
        SEPPIA_CHECK(out.storage != weights::Storage::fp8_e4m3 ||
                         source.shards.front()->source_container != weights::Container::safetensors,
                     "ple: FP8 safetensors PLE table missing weight_scale");
    }
    if (out.host.loaded() && auto_prefault) start_ple_prefault(out.host);
    return out.host.loaded();
}

}  // namespace seppia::models::qwen4
