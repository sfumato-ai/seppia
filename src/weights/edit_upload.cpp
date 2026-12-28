#include "weights/edit_upload.h"

#include "core/check.h"
#include "cuda/buffer.h"
#include "cuda/check.h"

#include <cstddef>
#include <memory>
#include <span>
#include <utility>

namespace seppia::weights {
namespace {

const float* resolve_ptr(const std::byte* base, std::size_t offset) noexcept {
    if (offset == k_no_edit_offset) return nullptr;
    return reinterpret_cast<const float*>(base + offset);
}

void delete_device_buffer(void* p) { delete static_cast<cuda::DeviceBuffer*>(p); }

}  // namespace

edit::Plan upload_edit(const ParsedEditPlan& parsed, Stream stream, const ModelConfig& config) {
    edit::Plan plan{};
    if (parsed.kind == edit::Kind::none || parsed.blob.empty()) return plan;

    const int visits = config.effective_visits();
    SEPPIA_CHECK(visits > 0 && parsed.hidden == config.hidden &&
                     static_cast<std::size_t>(visits) == parsed.attn.size() &&
                     static_cast<std::size_t>(visits) == parsed.mlp.size(),
                 "weights::upload_edit: ModelConfig effective_visits mismatch with edit plan");
    const std::size_t n_visits = static_cast<std::size_t>(visits);

    std::unique_ptr<void, void (*)(void*)> owner(new cuda::DeviceBuffer(parsed.blob.size()),
                                                 &delete_device_buffer);
    auto* buf = static_cast<cuda::DeviceBuffer*>(owner.get());
    buf->copy_from_host_async(parsed.blob.data(), parsed.blob.size(), stream);
    cuda::sync_setup(stream);

    const auto* base = static_cast<const std::byte*>(buf->data());
    plan.attn.resize(n_visits);
    plan.mlp.resize(n_visits);
    auto populate = [&](std::span<const EditVisitOffsets> src, std::vector<edit::Visit>& dst) {
        for (std::size_t v = 0; v < n_visits; ++v) {
            dst[v].ablation_dir = resolve_ptr(base, src[v].ablation_dir_off);
            dst[v].ablation_detector = resolve_ptr(base, src[v].ablation_detector_off);
            dst[v].ablation_params = resolve_ptr(base, src[v].ablation_params_off);
            dst[v].steer_vec = resolve_ptr(base, src[v].steer_vec_off);
            dst[v].steer_alpha = src[v].steer_alpha;
            dst[v].ablation = src[v].ablation;
        }
    };

    plan.kind = parsed.kind;
    plan.hash = parsed.hash;
    populate(parsed.attn, plan.attn);
    populate(parsed.mlp, plan.mlp);
    plan.device_owner = std::move(owner);
    return plan;
}

}  // namespace seppia::weights

namespace seppia::edit {

Plan load(const Settings& settings, Stream stream, const ModelConfig& cfg) {
    return weights::upload_edit(weights::parse_edit(settings, cfg), stream, cfg);
}

}  // namespace seppia::edit
