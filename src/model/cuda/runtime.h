#pragma once

#include "core/cuda/graph.h"
#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "kernels/control/control.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/arch.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace seppia::model {

struct Weights;
struct Layer;
struct State;
struct Buffers;
struct Workspace;
class Decoder;
class VisionEncoder;

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    gpu::Facts facts{};
    gpu::Profile profile{};
    weights::Policy policy{};
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool enable_spec = false;
};

struct PrefillRequest {
    std::span<const int32_t> tokens;
    std::span<const PromptImage> images;
    int start_pos = 0;
    bool record_taps = false;
    CancelToken cancel{};
};

struct PrefillResult {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct SpecStats {
    int generated_tokens = 0;
    int rounds = 0;
    int accepted_tokens = 0;
    FinishReason finish = FinishReason::stop;
};

class Runtime {
  public:
    Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan,
            std::unique_ptr<Weights> preloaded_weights = nullptr);
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    Stream stream() const noexcept { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept { return edit_; }
    const weights::Policy& resolved_policy() const noexcept { return resolved_policy_; }
    uint64_t model_hash() const noexcept { return model_hash_; }
    int max_ctx_tokens() const noexcept { return cfg_.max_ctx_tokens; }
    int vocab_size() const noexcept { return arch::k_vocab_unpadded; }
    bool has_vision() const noexcept { return vision_ != nullptr; }
    bool has_width(int m) const noexcept;
    std::span<const int> verify_widths() const noexcept;

    draft::SharedWeights shared_drafter_weights() const noexcept;

    void bind_drafter(draft::Drafter* drafter);
    void finalize_ctx_and_graphs(int fitted_ctx_tokens);
    void reset_state();

    void set_inputs(std::span<const int32_t> tokens, int position);
    const float* run_step(int m);
    const float* run_step_eager(int m);
    void run_greedy_step1();
    const float* decode_logits(int32_t token, int position);

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr);
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel);
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel);

    std::size_t checkpoint_bytes() const noexcept;
    std::size_t full_rows_bytes(int tokens) const noexcept;
    void save_device_checkpoint();
    void restore_device_checkpoint();
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const;
    std::vector<DeviceSpan> park_write_spans(int tokens);
    const float* checkpoint_logits_dev() const noexcept;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const;

  private:
    RuntimeConfig cfg_;
    weights::Policy resolved_policy_;
    uint64_t model_hash_ = 0;
    cuda::OwnedStream stream_;
    cuda::OwnedStream capture_stream_;
    std::unique_ptr<Weights> weights_;
    edit::Plan edit_;
    std::unique_ptr<State> state_;
    std::unique_ptr<Workspace> ws_;
    std::unique_ptr<Decoder> decoder_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    struct PrunedUnembed {
        cuda::DeviceBuffer index_buf;
        cuda::DeviceBuffer ws_buf;
        kernels::head::pruned::Index index{};
        kernels::head::pruned::Workspace ws{};
        weights::Dense unpadded_weights{};
        bool ready = false;
        void reset() noexcept {
            index_buf = {};
            ws_buf = {};
            index = {};
            ws = {};
            unpadded_weights = {};
            ready = false;
        }
    };

    std::array<cuda::Graph, 4> step_graphs_{};
    cuda::Graph greedy_step1_graph_;
    PrunedUnembed pruned_unembed_{};
    std::array<bool, 4> step_has_history_{};
    std::array<bool, 4> width_enabled_{};
    std::vector<int> verify_widths_;
    cuda::Graph verify_switch_graph_;
    bool has_verify_switch_ = false;
    cuda::MappedHost chain_host_;
    std::array<cuda::Event, 2> chain_done_{};
};

}  // namespace seppia::model
