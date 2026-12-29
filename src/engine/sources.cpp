#include "engine/sources.h"

#include "weights/io/checkpoint.h"
#include "core/math.h"
#include "core/os.h"
#include "engine/options.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

namespace fs = std::filesystem;

enum class Origin { weights, overridden, adapter, file };

struct Input {
    fs::path path;
    Origin origin;
};

struct Artifact {
    fs::path path;
    os::FileVersion version;

    bool operator==(const Artifact&) const = default;
};

void observe(const Input& input, std::vector<Artifact>& files) {
    auto add = [&](const fs::path& path) {
        const auto version = os::file_version(path);
        if (!version) throw std::runtime_error(os::path_utf8(path) + ": cannot identify source");
        files.push_back({path, *version});
    };
    if (input.origin == Origin::file) {
        add(input.path);
        return;
    }
    if (input.origin == Origin::adapter) {
        const auto path = fs::is_directory(input.path)
                              ? input.path / "adapter_model.safetensors" : input.path;
        add(path);
        const auto config = path.parent_path() / "adapter_config.json";
        if (fs::is_regular_file(config)) add(config);
        return;
    }
    const auto resolved = weights::checkpoint::resolve_model_path(input.path);
    const auto sources = weights::checkpoint::collect_fingerprint_sources(
        resolved, input.origin == Origin::overridden);
    if (sources.files.empty()) {
        throw std::runtime_error(os::path_utf8(resolved) + ": no checkpoint files");
    }
    for (const auto& file : sources.files) add(file);
    for (const auto* name : {"config.json", "params.json", "generation_config.json",
                             "tokenizer_config.json", "tokenizer.json", "tiktoken.model",
                             "tekken.json", "chat_template.jinja"}) {
        const auto path = weights::checkpoint::find_meta_file(resolved, name);
        if (path && std::find(sources.files.begin(), sources.files.end(), *path) == sources.files.end()) {
            add(*path);
        }
    }
}

}  // namespace

struct Sources::Inventory {
    std::vector<Input> inputs;
    std::vector<Artifact> files;
    uint64_t id = 0;
};

Sources Sources::capture(const ResolvedOptions& resolved,
                         const models::FootprintProbeInput& probe,
                         const models::VisionSource& vision) {
    auto inventory = std::make_shared<Inventory>();
    auto add = [&](const fs::path& path, Origin origin) {
        if (!path.empty()) inventory->inputs.push_back({path, origin});
    };
    add(probe.model_path, probe.host_table_path ? Origin::overridden : Origin::weights);
    for (const auto& path : probe.extra_weights) add(path, Origin::weights);
    if (probe.host_table_path) add(*probe.host_table_path, Origin::weights);
    if (vision.path && *vision.path != probe.model_path) add(*vision.path, Origin::weights);
    for (const auto& adapter : probe.loras) add(adapter.path, Origin::adapter);
    const auto& edit = resolved.options.edit;
    if (edit.ablation_path) add(*edit.ablation_path, Origin::file);
    if (edit.steer_path) add(*edit.steer_path, Origin::file);
    for (const auto& control : edit.control_vectors) add(control.path, Origin::file);
    if (probe.has_drafter) {
        const auto& draft = resolved.options.drafter;
        if (draft.weights_path) add(*draft.weights_path, Origin::weights);
        if (draft.shortlist_path) add(*draft.shortlist_path, Origin::file);
        if (draft.suffix_corpus_path) add(*draft.suffix_corpus_path, Origin::file);
        if (draft.expert_profile_path) add(*draft.expert_profile_path, Origin::file);
    }
    for (const auto& input : inventory->inputs) observe(input, inventory->files);
    for (const auto& file : inventory->files) {
        inventory->id = math::fnv1a64(os::path_utf8(file.path), inventory->id);
        inventory->id = math::hash_combine(inventory->id, file.version.fingerprint());
    }
    Sources sources;
    sources.files_ = std::move(inventory);
    return sources;
}

uint64_t Sources::id() const noexcept { return files_ ? files_->id : 0; }

void Sources::revalidate() const {
    if (!files_) return;
    std::vector<Artifact> current;
    current.reserve(files_->files.size());
    for (const auto& input : files_->inputs) observe(input, current);
    const auto [planned, observed] = std::mismatch(files_->files.begin(), files_->files.end(),
                                                    current.begin(), current.end());
    if (planned == files_->files.end() && observed == current.end()) return;
    const auto& file = planned == files_->files.end() ? *observed : *planned;
    throw std::runtime_error(os::path_utf8(file.path) + ": source changed during model startup");
}

}  // namespace seppia::engine
