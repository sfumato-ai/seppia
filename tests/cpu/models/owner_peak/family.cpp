#include "core/bump.h"
#include "core/checkpoint.h"
#include "models/owner_peak/owner_peak.h"
#include "models/owner_peak/probe.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::owner_peak {
namespace {

constexpr int k_rows = 34;
constexpr int k_channels = 64;
constexpr std::size_t k_page_bytes = 16 * k_channels * 2 * sizeof(std::uint16_t);

ModelConfig model_config() noexcept {
    return {.hidden = k_channels, .num_layers = 1, .q_heads = 1, .kv_heads = 1,
            .head_dim = k_channels, .vocab_size = k_rows, .vocab_padded = k_rows};
}

const checkpoint::TensorInfo& projection(const checkpoint::Bundle& source) {
    const auto& tensor = source.require("pair.weight");
    if (tensor.storage != weights::Storage::f32 || !tensor.data ||
        tensor.bytes != k_rows * k_channels * sizeof(float) ||
        tensor.shape != std::vector<std::int64_t>{k_rows, k_channels}) {
        throw std::invalid_argument("owner_peak requires pair.weight [34,64] F32");
    }
    return tensor;
}

// A split produces every pair between the left and right groups, one product
// per channel. Dispatch widths close to half the table need the most space.
std::span<float> pair_products(Bump& arena, int width) {
    if (width <= 0 || width >= k_rows) throw std::invalid_argument("owner_peak width");
    const auto count = static_cast<std::size_t>(width) * (k_rows - width) * k_channels;
    auto* data = arena.alloc<float>(count);
    return data ? std::span(data, count) : std::span<float>{};
}

gpu::ModelFootprint probe(const FootprintProbeInput& input) {
    const checkpoint::Bundle source(input.model_path);
    gpu::ModelFootprint result;
    result.static_dense_bytes = projection(source).bytes;
    auto peak = Bump::measure();
    for (int width = 1; width < k_rows; ++width) {
        auto arena = Bump::measure();
        pair_products(arena, width);
        peak.take_max(arena);
    }
    result.prefill = gpu::WorkingSet{peak.used_bytes()};
    result.max_position_embeddings = k_rows;
    result.default_kv_format = kv::Format::bf16;
    result.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)] = {16, k_page_bytes};
    result.kv_backing = gpu::KvBacking::linear;
    return result;
}

class PeakRuntime final : public ModelRuntime {
  public:
    PeakRuntime(const RuntimeConfig& config, edit::Plan plan)
        : config_(config), plan_(std::move(plan)),
          workspace_(config.memory_plan.cards.at(0).scratch_and_graph_bytes) {
        const checkpoint::Bundle source(config.model_path);
        const auto& tensor = projection(source);
        std::memcpy(table_.data(), tensor.data, tensor.bytes);
    }

    bool has_width(int width) const noexcept override { return width > 0 && width < k_rows; }
    const float* run_step_eager(int width) override {
        auto arena = Bump::over(workspace_.data(), workspace_.size());
        auto products = pair_products(arena, width);
        auto dst = products.begin();
        for (int left = 0; left < width; ++left) {
            for (int right = width; right < k_rows; ++right) {
                for (int c = 0; c < k_channels; ++c) {
                    *dst++ = table_[left * k_channels + c] * table_[right * k_channels + c];
                }
            }
        }
        logits_[0] = std::accumulate(products.begin(), products.end(), 0.f);
        return logits_.data();
    }

    const float* run_step(int width) override { return run_step_eager(width); }
    const ModelConfig& config() const noexcept override { return config_.model; }
    const gpu::Facts& facts() const noexcept override { return config_.facts; }
    const gpu::Paths& paths() const noexcept override { return config_.profile.precision.paths; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return config_.policy; }
    uint64_t model_hash() const noexcept override { return 0; }
    std::string_view family_name() const noexcept override { return "owner_peak"; }
    std::string_view default_model_id() const noexcept override { return family_name(); }
    int vocab_size() const noexcept override { return k_rows; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override {
        if (new_max_ctx_tokens > 0 && new_max_ctx_tokens < config_.max_ctx_tokens) {
            config_.max_ctx_tokens = new_max_ctx_tokens;
        }
    }
    kv::Format kv_format() const noexcept override { return config_.memory_plan.resolved_kv_format; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    std::span<const int> verify_widths() const noexcept override { return {}; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    std::size_t finalize_reserve_bytes() const noexcept override { return 0; }
    BatchSpec batch_spec() const noexcept override { return {.kv_page_bytes = k_page_bytes}; }
    KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
    void reset_state() override { logits_.fill(0.f); }
    void clear_caches() override { reset_state(); }
    void copy_logits_to_host(const float* values, std::span<float> out) const override {
        if (out.size() != logits_.size()) throw std::invalid_argument("owner_peak output size");
        std::copy_n(values, out.size(), out.begin());
    }

    void bind_drafter(draft::Drafter*) override { unsupported(); }
    void init_batch_pool(const PoolConfig&) override { unsupported(); }
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t) override {
        unsupported();
    }
    void reset_slot(int32_t) override { unsupported(); }
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {
        unsupported();
    }
    void copy_slot(SlotRef, SlotRef) override { unsupported(); }
    SlotSampleResult sample_slot_logits(int32_t, const SlotSampling&, const uint32_t*, int) override {
        unsupported();
    }
    BatchResult step_batch(const BatchRequest&) override { unsupported(); }
    void set_inputs(std::span<const int32_t>, int) override { unsupported(); }
    void run_greedy_step1() override { unsupported(); }
    const float* decode_logits(int32_t, int) override { unsupported(); }
    PrefillResult prefill(const PrefillRequest&, draft::Drafter*) override { unsupported(); }
    SpecStats run_spec_decode(const float*, int, int, const Sampling&, std::span<const int32_t>,
                              draft::Drafter&, const std::function<bool(std::span<const int32_t>)>&,
                              CancelToken, std::span<const int32_t>, const SpecRoundHook*) override {
        unsupported();
    }

  private:
    [[noreturn]] static void unsupported() { throw std::logic_error("owner_peak is eager-only"); }
    RuntimeConfig config_;
    edit::Plan plan_;
    std::vector<std::byte> workspace_;
    std::array<float, k_rows * k_channels> table_{};
    std::array<float, k_rows> logits_{};
};

}  // namespace

const Family& family() noexcept {
    static constexpr Family value{
        .id = ArchFamily::owner_peak,
        .name = "owner_peak",
        .matches_arch = [](std::string_view arch) noexcept { return arch == "owner_peak"; },
        .default_config = &model_config,
        .probe_footprint = &probe,
        .caps = {.has_runtime = true},
    };
    return value;
}

void register_family() {
    register_factory(ArchFamily::owner_peak, [](const RuntimeConfig& config, edit::Plan plan)
                     -> std::unique_ptr<ModelRuntime> {
        return std::make_unique<PeakRuntime>(config, std::move(plan));
    });
}

}  // namespace seppia::models::owner_peak
