#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/uploader.h"
#include "models/common/stage.h"
#include "models/qwen4/adapters.h"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {

LoraSet load_loras(const Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                   const checkpoint::Bundle& bundle, Stream stream) {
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

}  // namespace seppia::models::qwen4
