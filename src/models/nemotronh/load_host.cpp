#include "models/nemotronh/load_host.h"

#include "core/math.h"
#include "models/common/exl3_host.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::models::nemotronh {

int expert_slots(const gpu::LayerExpertPlan& p, int layer, int verify_rows) {
    const int backing = p.primary_vram_slots == k_experts ? 0 : k_experts;
    if (p.layer != layer || p.peer_device_id >= 0 || p.peer_vram_slots ||
        p.fetch_scratch_slots || p.is_elastic || verify_rows < 1 || verify_rows > k_experts / k_top_k ||
        p.primary_vram_slots < k_top_k * verify_rows || p.primary_vram_slots > k_experts ||
        p.ram_slots != backing || p.nvme_slots != 0) {
        throw std::invalid_argument("nemotronh: incompatible expert placement at layer " +
                                    std::to_string(layer));
    }
    return p.primary_vram_slots;
}

namespace {

using Storage = weights::Storage;
using Tensor = checkpoint::TensorInfo;

struct LayoutBuilder {
    const checkpoint::Bundle& bundle;
    std::vector<Transfer>* transfers;
    std::size_t bytes = 0;
    std::size_t host_bytes = 0;
    std::size_t stage_bytes = 0;

    std::size_t reserve(std::size_t per_tensor, int count = 1) {
        constexpr std::size_t max_bytes = std::numeric_limits<std::size_t>::max();
        if (bytes > max_bytes - 255 || count <= 0 ||
            per_tensor > (max_bytes - bytes - 255) / count) {
            throw std::overflow_error("nemotronh: weight size overflow");
        }
        const std::size_t offset = math::align_up(bytes, std::size_t{256});
        bytes = offset + per_tensor * count;
        return offset;
    }

    std::size_t tensor(const std::string& name, Storage storage, std::initializer_list<int64_t> shape) {
        const Tensor& t = bundle.require(name);
        std::size_t expected = storage == Storage::f32 ? 4u : 2u;
        for (const int64_t dim : shape) expected *= static_cast<std::size_t>(dim);
        if (t.storage != storage || !std::ranges::equal(t.shape, shape) || t.bytes != expected) {
            throw std::invalid_argument("nemotronh: tensor shape or dtype mismatch for " + name);
        }
        const auto dst = reserve(t.bytes);
        if (transfers) transfers->push_back({&t, dst});
        return dst;
    }

    MatrixLayout matrix(const std::string& base, const std::string& name, int inputs, int outputs,
                        int count = 1, int live = 1, int layer = -1, int plane = 0) {
        MatrixLayout l{};
        l.inputs = inputs;
        l.outputs = outputs;
        for (int i = 0; i < count; ++i) {
            const std::string stem =
                count == 1 ? base + name : base + "experts." + std::to_string(i) + "." + name;
            const Tensor& tr = bundle.require(stem + ".trellis");
            const Tensor& su = bundle.require(stem + ".suh");
            const Tensor& sv = bundle.require(stem + ".svh");
            const Tensor& cb = bundle.require(stem + ".mul1");
            const int words = model::mul1_tile_words(tr, inputs, outputs);
            model::check_exl3_vec(su, inputs, su.name);
            model::check_exl3_vec(sv, outputs, sv.name);
            if (model::detect_exl3_codebook(bundle, stem) != weights::Exl3Codebook::mul1) {
                throw std::invalid_argument("nemotronh: invalid codebook for " + stem);
            }
            model::check_mul1_multiplier(cb);
            if (i == 0) {
                l.tile_words = words;
                l.trellis = reserve(tr.bytes, live);
                l.suh = reserve(su.bytes, live);
                l.svh = reserve(sv.bytes, live);
                if (live < count) {
                    l.host_offset = host_bytes;
                    const auto stage = l.bytes() * count;
                    stage_bytes = std::max(stage_bytes, stage);
                    host_bytes += stage;
                }
            }
            if (words != l.tile_words) {
                throw std::invalid_argument("nemotronh: mixed bit rates within expert bank " + stem);
            }
            if (transfers) {
                const bool spill = live < count;
                const auto u = l.host_offset + count * tr.bytes;
                const auto v = u + count * su.bytes;
                const int bank = spill ? layer : -1;
                transfers->push_back({&tr, (spill ? l.host_offset : l.trellis) + i * tr.bytes, bank, plane, i});
                transfers->push_back({&su, (spill ? u : l.suh) + i * su.bytes, bank, plane + 1, i});
                transfers->push_back({&sv, (spill ? v : l.svh) + i * sv.bytes, bank, plane + 2, i});
            }
        }
        return l;
    }
};

}  // namespace

WeightLayout plan_weights(const checkpoint::Bundle& bundle, std::vector<Transfer>* transfers,
                          std::span<const gpu::LayerExpertPlan> placement, int verify_rows) {
    if (!placement.empty() && placement.size() != k_expert_layers) {
        throw std::invalid_argument("nemotronh: incomplete expert placement");
    }
    std::size_t bank = 0;
    LayoutBuilder b{bundle, transfers};
    WeightLayout w{};
    w.embeddings = b.tensor("backbone.embeddings.weight", Storage::bf16, {k_vocab, k_hidden});
    for (int i = 0; i < k_layers; ++i) {
        const std::string base = "backbone.layers." + std::to_string(i) + ".";
        const std::string m = base + "mixer.";
        auto& l = w.layers[i];
        l.norm = b.tensor(base + "norm.weight", Storage::bf16, {k_hidden});
        switch (k_pattern[i]) {
            case 'M':
                l.in = b.matrix(m, "in_proj", k_hidden, k_mamba_projection_cols);
                l.out = b.matrix(m, "out_proj", k_mamba_output_cols, k_hidden);
                l.conv = b.tensor(m + "conv1d.weight", Storage::bf16, {k_mamba_conv_cols, 1, 4});
                l.bias = b.tensor(m + "conv1d.bias", Storage::bf16, {k_mamba_conv_cols});
                l.a_log = b.tensor(m + "A_log", Storage::bf16, {k_mamba_heads});
                l.d = b.tensor(m + "D", Storage::bf16, {k_mamba_heads});
                l.dt_bias = b.tensor(m + "dt_bias", Storage::bf16, {k_mamba_heads});
                l.group_norm = b.tensor(m + "norm.weight", Storage::bf16, {k_mamba_output_cols});
                break;
            case 'E':
                if (!placement.empty()) {
                    l.live_slots = expert_slots(placement[bank++], i, verify_rows);
                }
                l.in = b.matrix(m, "up_proj", k_hidden, k_padded_inter, k_experts, l.live_slots, i, 0);
                l.out = b.matrix(m, "down_proj", k_padded_inter, k_hidden, k_experts, l.live_slots, i, 3);
                l.shared_up = b.matrix(m, "shared_experts.up_proj", k_hidden, k_shared_inter);
                l.shared_down = b.matrix(m, "shared_experts.down_proj", k_shared_inter, k_hidden);
                l.gate = b.tensor(m + "gate.weight", Storage::f16, {k_experts, k_hidden});
                l.correction = b.tensor(m + "gate.e_score_correction_bias", Storage::f32, {k_experts});
                break;
            case '*':
                l.in = b.matrix(m, "q_proj", k_hidden, k_query);
                l.k = b.matrix(m, "k_proj", k_hidden, k_kv);
                l.v = b.matrix(m, "v_proj", k_hidden, k_kv);
                l.out = b.matrix(m, "o_proj", k_query, k_hidden);
                break;
        }
    }
    w.final_norm = b.tensor("backbone.norm_f.weight", Storage::bf16, {k_hidden});
    w.head = b.matrix("", "lm_head", k_hidden, k_vocab);
    w.bytes = b.bytes;
    w.host_bytes = b.host_bytes;
    w.stage_bytes = b.stage_bytes;
    return w;
}

}  // namespace seppia::models::nemotronh
