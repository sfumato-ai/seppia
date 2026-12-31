#include "cli/doctor.h"

#include "cli/history.h"
#include "weights/io/checkpoint.h"
#include "core/os.h"
#include "core/json.h"
#include "spec/dflash2/config.h"
#include "spec/suffix.h"
#include "models/common/registry.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli::doctor {
namespace {

namespace fs = std::filesystem;

bool has_shard_mtp(const fs::path& dir) {
    std::error_code ec;
    const fs::path index = dir / "model.safetensors.index.json";
    if (!fs::is_regular_file(index, ec)) return false;
    try {
        const nlohmann::json j = parse::json_checked<nlohmann::json>(os::read_text(index));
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
    if (weights::checkpoint::read_optional_meta_text(resolved, "chat_template.jinja").has_value()) {
        return "chat_template.jinja";
    }
    if (const auto tok_cfg = weights::checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json")) {
        try {
            const auto j = parse::json_checked<nlohmann::json>(*tok_cfg);
            if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string() &&
                !j["chat_template"].get_ref<const std::string&>().empty()) {
                return "tokenizer_config.json";
            }
        } catch (...) {
        }
    }
    return "builtin";
}

std::optional<std::string_view> detect_file_tokenizer(const fs::path& resolved) {
    for (const char* name : {"tokenizer.json", "tekken.json", "tiktoken.model"}) {
        if (weights::checkpoint::read_optional_meta_text(resolved, name).has_value()) return name;
    }
    return std::nullopt;
}

std::optional<fs::path> find_mmproj_sidecar(const fs::path& model) {
    const std::vector<fs::path> matches =
        weights::checkpoint::probe_sidecar_ggufs(model, &weights::checkpoint::is_mmproj_gguf);
    if (matches.empty()) return std::nullopt;
    return matches.front();
}

std::string check_split_gguf_shards(const fs::path& resolved, const weights::gguf::File& primary) {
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

bool check_optional_dir(const fs::path& dir, std::string& error_out) {
    if (dir.empty()) return false;
    std::error_code ec;
    const fs::file_status st = fs::status(dir, ec);
    if (ec) {
        if (ec != std::errc::no_such_file_or_directory) {
            error_out = os::path_utf8(dir) + ": " + ec.message();
        }
        return false;
    }
    if (!fs::exists(st)) return false;
    if (!fs::is_directory(st)) {
        error_out = os::path_utf8(dir) + ": not a directory";
        return false;
    }
    return true;
}

CorpusReport probe_corpus_report(const fs::path& path, bool require_present) {
    CorpusReport c{};
    if (path.empty()) return c;
    std::error_code ec;
    const fs::file_status st = fs::status(path, ec);
    if (!require_present) {
        if (ec && ec != std::errc::no_such_file_or_directory) {
            c.path = path;
            c.error = os::path_utf8(path) + ": " + ec.message();
            return c;
        }
        if (ec || !fs::exists(st)) return c;
    }
    c.path = path;
    c.exists = !ec && fs::exists(st);
    try {
        const spec::SuffixCorpusInfo info = spec::probe_suffix_corpus(path);
        c.tokens = info.num_tokens;
        c.entries = info.num_entries;
    } catch (const std::exception& e) {
        c.error = e.what();
    }
    return c;
}

}  // namespace

ModelReport probe_model(const fs::path& path) {
    ModelReport m{};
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
        resolved = weights::checkpoint::resolve_model_path(path);
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    const fs::path abs_path = fs::absolute(resolved, ec);
    m.resolved_path = ec ? resolved : abs_path;
    const bool is_dir = fs::is_directory(resolved, ec);
    const bool is_ckpt_file = weights::checkpoint::is_checkpoint_file(resolved);
    if (!is_dir && !is_ckpt_file) {
        m.error = "expected model directory or checkpoint file (.gguf, .safetensors, .seppia, .basalt)";
        return m;
    }
    std::optional<weights::checkpoint::GgufMeta> primary;
    try {
        primary = weights::checkpoint::open_gguf_meta(resolved);
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    m.is_gguf = primary.has_value();
    if (m.is_gguf) {
        m.has_config = true;
        if (std::string shard_err = check_split_gguf_shards(resolved, **primary);
            !shard_err.empty()) {
            m.error = std::move(shard_err);
        }
        const auto gguf_tok_model = primary->gguf->kv_string("tokenizer.ggml.model");
        const bool has_gguf_tokens = primary->gguf->find_kv("tokenizer.ggml.tokens") != nullptr;
        if (gguf_tok_model.has_value() || has_gguf_tokens) {
            m.has_tokenizer = true;
            m.tokenizer = gguf_tok_model.has_value() && !gguf_tok_model->empty()
                              ? ("gguf (" + std::string(*gguf_tok_model) + ")")
                              : "gguf";
        } else if (const auto file_tok = detect_file_tokenizer(resolved)) {
            m.has_tokenizer = true;
            m.tokenizer = std::string(*file_tok);
        } else {
            m.has_tokenizer = false;
            m.tokenizer = "missing";
            if (m.error.empty()) m.error = "missing GGUF tokenizer metadata or sibling tokenizer";
        }
        if (const auto tpl = primary->gguf->kv_string("tokenizer.chat_template");
            tpl.has_value() && !tpl->empty()) {
            m.chat_template = "gguf";
        } else {
            m.chat_template = detect_chat_template_meta(resolved);
        }
    } else {
        const fs::path meta_dir = is_dir ? resolved : resolved.parent_path();
        m.has_config = weights::checkpoint::read_optional_meta_text(resolved, "config.json").has_value() ||
                       weights::checkpoint::read_optional_meta_text(resolved, "params.json").has_value();
        const auto file_tok = detect_file_tokenizer(resolved);
        m.has_tokenizer = file_tok.has_value();
        m.tokenizer = file_tok.has_value() ? std::string(*file_tok) : "missing";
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
    m.dflash2_path =
        find_sidecar([](const fs::path& p) { return spec::dflash2::discover_checkpoint(p); });
    m.mmproj_path = find_sidecar(find_mmproj_sidecar);
    m.ple_env = os::env_var("SEPPIA_PLE_PATH");
    return m;
}

HistoryReport probe_history(const fs::path& opencode_dir, const fs::path& claude_dir,
                            const fs::path& suffix_corpus_env,
                            const fs::path& default_suffix_corpus) {
    HistoryReport h{};
    h.opencode_dir = opencode_dir;
    if (check_optional_dir(opencode_dir, h.opencode_error)) {
        const fs::path db = opencode_dir / "opencode.db";
        const fs::path storage = opencode_dir / "storage" / "part";
        std::error_code db_ec;
        const bool db_exists = fs::exists(db, db_ec);
        std::error_code st_ec;
        h.has_opencode_storage = fs::is_directory(storage, st_ec);
        if (db_ec) {
            h.opencode_error = os::path_utf8(db) + ": " + db_ec.message();
        } else if (db_exists) {
            h.has_opencode_db = true;
            try {
                h.opencode_schema = history::probe_opencode_db(db);
            } catch (const std::exception& e) {
                h.opencode_error = e.what();
            }
        } else if (st_ec && st_ec != std::errc::no_such_file_or_directory) {
            h.opencode_error = os::path_utf8(storage) + ": " + st_ec.message();
        } else if (h.has_opencode_storage) {
            h.opencode_schema = history::OpencodeSchema::storage;
        }
    }

    h.claude_dir = claude_dir;
    if (check_optional_dir(claude_dir, h.claude_error)) {
        std::error_code dir_ec;
        fs::directory_iterator it(claude_dir, dir_ec);
        (void)it;
        if (dir_ec) {
            h.claude_error = os::path_utf8(claude_dir) + ": " + dir_ec.message();
        } else {
            h.has_claude = true;
        }
    }

    h.suffix_corpus_env = probe_corpus_report(suffix_corpus_env, true);
    if (default_suffix_corpus != suffix_corpus_env) {
        h.default_suffix_corpus = probe_corpus_report(default_suffix_corpus, false);
    }
    return h;
}

}  // namespace seppia::cli::doctor
