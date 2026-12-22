#include "cli/doctor_core.h"

#include "core/checkpoint.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

bool has_shard_mtp(const fs::path& dir) {
    std::error_code ec;
    const fs::path index = dir / "model.safetensors.index.json";
    if (!fs::is_regular_file(index, ec)) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(os::read_text(index));
        const auto it = j.find("weight_map");
        if (it == j.end() || !it->is_object()) return false;
        for (const auto& [name, shard] : it->items()) {
            (void)shard;
            if (name.starts_with("mtp.") || name.starts_with("model.mtp.")) return true;
        }
    } catch (...) {
    }
    return false;
}

std::string detect_chat_template_meta(const fs::path& resolved) {
    if (checkpoint::read_optional_meta_text(resolved, "chat_template.jinja").has_value()) {
        return "chat_template.jinja";
    }
    if (const auto tok_cfg = checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json")) {
        try {
            const auto j = nlohmann::json::parse(*tok_cfg);
            if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string() &&
                !j["chat_template"].get_ref<const std::string&>().empty()) {
                return "tokenizer_config.json";
            }
        } catch (...) {
        }
    }
    return "builtin";
}

std::optional<fs::path> find_mmproj_sidecar(const fs::path& model) {
    const std::vector<fs::path> matches =
        checkpoint::discover_sidecar_ggufs(model, &checkpoint::is_mmproj_gguf);
    if (matches.empty()) return std::nullopt;
    return matches.front();
}

std::string check_split_gguf_shards(const fs::path& resolved, const gguf::File& primary) {
    const std::string fname = os::path_utf8(resolved.filename());
    const auto shard = parse::numbered_shard(fname, ".gguf");
    uint32_t split_count = 1;
    if (const auto sc64 = primary.kv_u64("split.count")) {
        if (*sc64 <= 100000u) split_count = static_cast<uint32_t>(*sc64);
    }
    const uint32_t total = shard ? std::max(shard->total, split_count) : split_count;
    if (total <= 1) return {};
    if (!shard) {
        return "split GGUF declares split.count=" + std::to_string(total) +
               " but filename is not numbered";
    }
    parse::NumberedShard expected_shard = *shard;
    expected_shard.total = total;
    std::error_code ec;
    for (uint32_t idx = 1; idx <= total; ++idx) {
        const fs::path p =
            resolved.parent_path() /
            os::path_from_utf8(parse::format_numbered_shard(expected_shard, idx, ".gguf"));
        if (!fs::is_regular_file(p, ec)) {
            return "missing split GGUF shard " + std::to_string(idx) + " of " +
                   std::to_string(total) + ": " + os::path_utf8(p.filename());
        }
    }
    return {};
}

}  // namespace

DoctorModelReport probe_doctor_model(const fs::path& path) {
    DoctorModelReport m{};
    m.requested = true;
    m.requested_path = path;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        m.error = "not found";
        return m;
    }
    m.exists = true;
    fs::path resolved;
    try {
        resolved = checkpoint::resolve_model_path(path);
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    const fs::path abs_path = fs::absolute(resolved, ec);
    m.resolved_path = ec ? resolved : abs_path;
    const bool is_dir = fs::is_directory(resolved, ec);
    const bool is_ckpt_file = checkpoint::is_checkpoint_file(resolved);
    if (!is_dir && !is_ckpt_file) {
        m.error = "expected model directory or checkpoint file (.gguf, .safetensors, .seppia, .basalt)";
        return m;
    }
    checkpoint::PrimaryGguf primary;
    try {
        primary = checkpoint::open_primary_gguf(resolved);
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    m.is_gguf = static_cast<bool>(primary);
    if (m.is_gguf) {
        m.has_config = true;
        if (std::string shard_err = check_split_gguf_shards(resolved, *primary);
            !shard_err.empty()) {
            m.error = std::move(shard_err);
        }
        const auto gguf_tok_model = primary->kv_string("tokenizer.ggml.model");
        const bool has_gguf_tokens = primary->find_kv("tokenizer.ggml.tokens") != nullptr;
        const bool has_tok_json =
            checkpoint::read_optional_meta_text(resolved, "tokenizer.json").has_value();
        const bool has_tekken =
            checkpoint::read_optional_meta_text(resolved, "tekken.json").has_value();
        const bool has_tiktoken =
            checkpoint::read_optional_meta_text(resolved, "tiktoken.model").has_value();
        if (gguf_tok_model.has_value() || has_gguf_tokens) {
            m.has_tokenizer = true;
            m.tokenizer = gguf_tok_model.has_value() && !gguf_tok_model->empty()
                              ? ("gguf (" + std::string(*gguf_tok_model) + ")")
                              : "gguf";
        } else if (has_tok_json || has_tekken || has_tiktoken) {
            m.has_tokenizer = true;
            m.tokenizer =
                has_tok_json ? "tokenizer.json" : (has_tekken ? "tekken.json" : "tiktoken.model");
        } else {
            m.has_tokenizer = false;
            m.tokenizer = "missing";
            if (m.error.empty()) m.error = "missing GGUF tokenizer metadata or sibling tokenizer";
        }
        if (const auto tpl = primary->kv_string("tokenizer.chat_template");
            tpl.has_value() && !tpl->empty()) {
            m.chat_template = "gguf";
        } else {
            m.chat_template = detect_chat_template_meta(resolved);
        }
    } else {
        const fs::path meta_dir = is_dir ? resolved : resolved.parent_path();
        m.has_config = checkpoint::read_optional_meta_text(resolved, "config.json").has_value() ||
                       checkpoint::read_optional_meta_text(resolved, "params.json").has_value();
        const bool has_tok_json =
            checkpoint::read_optional_meta_text(resolved, "tokenizer.json").has_value();
        const bool has_tekken =
            checkpoint::read_optional_meta_text(resolved, "tekken.json").has_value();
        const bool has_tiktoken =
            checkpoint::read_optional_meta_text(resolved, "tiktoken.model").has_value();
        m.has_tokenizer = has_tok_json || has_tekken || has_tiktoken;
        m.tokenizer = has_tok_json ? "tokenizer.json"
                    : (has_tekken ? "tekken.json" : (has_tiktoken ? "tiktoken.model" : "missing"));
        m.chat_template = detect_chat_template_meta(resolved);
        const bool mtp_sidecar = fs::is_regular_file(meta_dir / "mtp.safetensors", ec);
        const bool mtp_inline = !mtp_sidecar && has_shard_mtp(meta_dir);
        m.has_mtp = mtp_sidecar || mtp_inline;
        m.mtp = mtp_sidecar ? "mtp.safetensors" : (mtp_inline ? "native" : "none");
        if (!m.has_config) {
            m.error = "missing config.json / params.json";
        } else if (!m.has_tokenizer) {
            m.error = "missing tokenizer.json / tekken.json / tiktoken.model";
        }
    }
    if (m.error.empty()) {
        try {
            const models::DetectedModel det = models::detect_model(resolved);
            const models::Family* fam = models::find_family(det.family);
            m.family = fam != nullptr ? std::string(fam->name) : det.arch_name;
            if (!m.has_mtp) {
                if (det.config.has_mtp || det.config.num_nextn_predict_layers > 0) {
                    m.has_mtp = true;
                    m.mtp = "native";
                } else if (auto sidecar = models::discover_sidecar_drafter(det.family, resolved);
                           sidecar.has_value()) {
                    m.has_mtp = true;
                    m.mtp = os::path_utf8(sidecar->filename());
                }
            }
            m.ok = true;
        } catch (const std::exception& e) {
            m.error = e.what();
        }
    }
    const auto find_sidecar = [&](auto fn) -> fs::path {
        if (auto p = fn(resolved)) return *p;
        if (resolved != path) {
            if (auto p = fn(path)) return *p;
        }
        return {};
    };
    m.dflash2_path = find_sidecar([](const fs::path& p) { return dflash2::discover_checkpoint(p); });
    m.mmproj_path = find_sidecar(find_mmproj_sidecar);
    m.ple_env = os::env_var("SEPPIA_PLE_PATH");
    return m;
}

}  // namespace seppia::cli
