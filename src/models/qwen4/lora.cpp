#include "models/qwen4/internal.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/log.h"
#include "core/uploader.h"
#include "models/common/stage.h"
#include "models/qwen4/adapters.h"

#include <algorithm>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {

LoraSet load_loras(const Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                   const checkpoint::Bundle& bundle, Stream stream) {
    SEPPIA_CHECK(cfg.loras.size() <= static_cast<std::size_t>(k_max_dynamic_loras),
                 "qwen4: too many dynamic LoRA adapters");
    LoraSet set{.count = cfg.loras.size()};
    if (cfg.loras.empty()) return set;
    const lora::Stack stack =
        open_adapters(bundle, model, cfg.loras, cfg.policy.is_embed_host, lora::Apply::dynamic);
    cuda::Uploader uploader;
    model::HostStage stage;
    std::unordered_set<std::string> applied;
    int max_rank = 1;
    const auto load = [&](const std::string& key, const weights::Dense& base) {
        std::vector<nn::LowRank> out(cfg.loras.size());
        for (std::size_t i = 0; i < out.size(); ++i) {
            const lora::HostLowRank host = lora::read_low_rank(stack, i, key, base.rows);
            if (host.rank == 0) continue;
            max_rank = std::max(max_rank, host.rank);
            applied.insert(key);
            const auto upload = [&](const std::vector<float>& values, int rows, int cols) {
                return weights::Dense{
                    .data = stage.upload_bf16_from_f32(values, set.heap, uploader, stream),
                    .rows = rows,
                    .cols = cols};
            };
            out[i] = {.down = upload(host.down, host.rank, base.cols),
                      .up = upload(host.up, base.rows, host.rank)};
        }
        return out;
    };
    for (const LayerWeights& lw : w.layers) {
        const std::string gp = "blk." + std::to_string(lw.idx) + ".";
        set.layers.push_back(
            {.in = load(gp + (lw.full_attn ? "attn_qkv.weight" : "attn_qkv_gate.weight"),
                        lw.full_attn ? lw.qsa.qkv : lw.gdn.qkv_z),
             .out = load(gp + (lw.full_attn ? "attn_output.weight" : "ssm_out.weight"),
                         lw.full_attn ? lw.qsa.o : lw.gdn.out)});
    }
    set.unit_scales = stage.upload_f32(
        std::vector<float>(static_cast<std::size_t>(max_rank), 1.0f), set.heap, uploader, stream);
    stage.flush(uploader, stream);
    uploader.drain();
    cuda::sync_setup(stream);
    lora::verify_all_applied(stack, lora::Apply::dynamic, applied, "qwen4 load");
    set.heap.trim();
    log::info("qwen4: dynamic LoRA on " + std::to_string(applied.size()) + " dense tensor(s)");
    return set;
}

bool Qwen4Runtime::set_loras(std::span<const std::pair<std::filesystem::path, float>> loras,
                             std::size_t reserved_vram_bytes) {
    if (!cfg_.use_dynamic_lora) return false;
    RuntimeConfig next = cfg_;
    next.loras.assign(loras.begin(), loras.end());
    LoraSet set = load_loras(*weights_, next, model_,
                             checkpoint::Bundle(cfg_.model_path, cfg_.extra_weights), stream_.get());
    std::size_t scratch_bytes = 0;
    {
        std::swap(weights_->loras, set);
        struct Restore {
            LoraSet& live;
            LoraSet& next;
            ~Restore() noexcept { std::swap(live, next); }
        } restore{weights_->loras, set};
        scratch_bytes = measure_decode_scratch_bytes(decode_scratch_rows());
    }
    const admission::Resource vram{admission::ResourceKind::device, set.heap.device()};
    if (scratch_bytes > state_->decode_scratch.capacity_bytes()) {
        throw admission::Exhausted(vram, "the adapters need a larger decode scratch");
    }
    const std::size_t freed_bytes = weights_->loras.heap.mapped_bytes();
    if (set.heap.mapped_bytes() > freed_bytes &&
        cuda::available_vram_above_floor(-1, cfg_.vram_floor_bytes) + freed_bytes <
            reserved_vram_bytes) {
        throw admission::Exhausted(vram, "no VRAM would be left for one request of full context");
    }

    sync_pending_draft_prompt();
    step_graphs_.trim_where([](const auto& entry) { return entry.key.lora != k_no_lora; },
                            stream_.get());
    cuda::sync_setup(stream_.get());
    std::swap(weights_->loras, set);
    std::ranges::fill(state_->slot_loras, k_no_lora);
    cfg_.loras.swap(next.loras);
    return true;
}

}  // namespace seppia::models::qwen4
