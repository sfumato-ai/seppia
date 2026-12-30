#include "core/os.h"
#include "weights/io/checkpoint.h"
#include "weights/bundle.h"

#include "seppia/spec.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/json.h"
#include "core/log.h"
#include "weights/io/pack_v3.h"
#include "core/parse.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace seppia::weights::checkpoint {
namespace {

std::filesystem::path canonical_file_key(const std::filesystem::path& p) {
    std::error_code ec;
    const auto c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    return std::filesystem::absolute(p, ec).lexically_normal();
}

bool has_gguf_extension(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".gguf";
}

bool has_safetensors_extension(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".safetensors";
}

bool has_pack_extension(const std::filesystem::path& path) {
    const std::string ext = parse::ascii_lower(os::path_utf8(path.extension()));
    return ext == ".seppia" || ext == ".basalt";
}

bool is_non_part1_pack_stem(const std::filesystem::path& path) {
    const std::string stem = os::path_utf8(path.stem());
    if (stem.size() < 4 || stem[stem.size() - 3] != '-') return false;
    const char d0 = stem[stem.size() - 2];
    const char d1 = stem[stem.size() - 1];
    if (d0 < '0' || d0 > '9' || d1 < '0' || d1 > '9') return false;
    return !(d0 == '0' && d1 == '1');
}

bool has_safetensors_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec)) continue;
        if (has_safetensors_extension(it->path())) return true;
    }
    return false;
}

bool is_safe_path_component(std::string_view comp) noexcept {
    if (comp.empty() || comp == "." || comp == "..") return false;
    for (const char c : comp) {
        if (c == '/' || c == '\\' || c == '\0' || c == ':') return false;
    }
    return true;
}

bool is_safe_relative_subpath(std::string_view subpath) noexcept {
    if (subpath.empty()) return true;
    if (subpath.front() == '/' || subpath.front() == '\\') return false;
    std::size_t pos = 0;
    while (pos < subpath.size()) {
        const std::size_t slash = subpath.find('/', pos);
        const std::string_view comp =
            (slash == std::string_view::npos) ? subpath.substr(pos)
                                              : subpath.substr(pos, slash - pos);
        if (slash == subpath.size() - 1 && comp.empty()) break;
        if (!is_safe_path_component(comp)) return false;
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    return true;
}

bool snapshot_has_model_files(const std::filesystem::path& snap_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (fs::directory_iterator it(snap_dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e_ec;
        const fs::path p = it->path();
        if (it->is_regular_file(e_ec)) {
            const std::string name = parse::ascii_lower(os::path_utf8(p.filename()));
            if (name == "config.json" || name == "params.json" || has_safetensors_extension(p) ||
                has_gguf_extension(p) || has_pack_extension(p)) {
                return true;
            }
            continue;
        }
        e_ec.clear();
        if (!it->is_directory(e_ec)) continue;
        const std::string dname = os::path_utf8(p.filename());
        if (dname.empty() || dname.front() == '.') continue;
        std::error_code sub_ec;
        for (fs::directory_iterator sit(p, sub_ec), send; !sub_ec && sit != send;
             sit.increment(sub_ec)) {
            std::error_code sf_ec;
            if (!sit->is_regular_file(sf_ec)) continue;
            const fs::path sp = sit->path();
            if (has_gguf_extension(sp) || has_safetensors_extension(sp) || has_pack_extension(sp)) {
                return true;
            }
        }
    }
    return false;
}

std::filesystem::path make_gguf_shard_path(const std::filesystem::path& sample_path,
                                           const parse::NumberedShard& shard, uint32_t idx_1based) {
    return sample_path.parent_path() /
           os::path_from_utf8(
               parse::format_numbered_shard(shard, idx_1based, os::path_utf8(sample_path.extension())));
}

std::optional<uint64_t> read_gguf_split_count(const std::filesystem::path& path) {
    const gguf::File gf(path);
    return gf.kv_u64("split.count");
}

std::vector<std::filesystem::path> probe_split_gguf_all(const std::filesystem::path& path,
                                                           bool allow_partial_trailing = false) {
    namespace fs = std::filesystem;
    const std::string fname = os::path_utf8(path.filename());
    const auto shard = parse::numbered_shard(fname, ".gguf");
    if (!shard || shard->total <= 1) return {path};

    std::vector<fs::path> all;
    all.reserve(shard->total);
    uint32_t first_missing = 0;
    fs::path first_missing_path;
    bool has_later_after_missing = false;
    for (uint32_t k = 1; k <= shard->total; ++k) {
        const fs::path cand = make_gguf_shard_path(path, *shard, k);
        std::error_code ec;
        if (fs::is_regular_file(cand, ec)) {
            if (first_missing == 0) {
                all.push_back(cand);
            } else {
                has_later_after_missing = true;
            }
        } else if (first_missing == 0) {
            first_missing = k;
            first_missing_path = cand;
        }
    }
    if (first_missing == 0) return all;

    const std::optional<uint64_t> split_count = read_gguf_split_count(path);
    if (!split_count.has_value() || *split_count <= 1) {
        log::info("checkpoint: " + fname + " has split filename but GGUF split.count=" +
                  (split_count.has_value() ? std::to_string(*split_count) : std::string("none")) +
                  "; loading as single-file GGUF");
        return {path};
    }
    if (allow_partial_trailing && first_missing > 1 && !has_later_after_missing) {
        log::info("checkpoint: " + fname + " missing trailing split GGUF shard(s) starting at " +
                  std::to_string(first_missing) + " of " + std::to_string(shard->total) +
                  "; continuing with external override");
        return all;
    }
    throw std::runtime_error("missing split GGUF shard " + std::to_string(first_missing) +
                             " of " + std::to_string(shard->total) + ": " +
                             os::path_utf8(first_missing_path));
}

std::string split_key(const parse::NumberedShard& info) {
    return parse::ascii_lower(info.prefix) + "|" + std::to_string(info.total) + "|" +
           std::to_string(info.width);
}

void check_shard_headroom(std::size_t shard_count) {
    if (shard_count <= 32) return;
    const os::HeadroomCheck chk = os::check_fd_vma_headroom(shard_count, os::fd_limit_info());
    if (chk.status == os::HeadroomStatus::insufficient) {
        throw std::runtime_error(chk.message);
    }
    if (chk.status == os::HeadroomStatus::low_warning) {
        log::warn(chk.message);
        perf::state().note_engine("loader_fd_headroom_low", chk.message.c_str());
    }
}

std::vector<std::filesystem::path> find_primary_checkpoints_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> ggufs;
    std::vector<fs::path> packs;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec)) continue;
        const fs::path p = it->path();
        if (has_gguf_extension(p)) {
            if (is_sidecar_gguf(parse::ascii_lower(os::path_utf8(p.filename())))) continue;
            ggufs.push_back(p);
        } else if (has_pack_extension(p)) {
            if (is_non_part1_pack_stem(p)) continue;
            if (pack::is_pack_file(p)) packs.push_back(p);
        }
    }

    std::unordered_set<std::string> first_shard_keys;
    for (const fs::path& p : ggufs) {
        if (const auto info = parse::numbered_shard(os::path_utf8(p.filename()), ".gguf");
            info && info->total > 1 && info->index == 1) {
            first_shard_keys.insert(split_key(*info));
        }
    }

    std::vector<fs::path> primary;
    primary.reserve(ggufs.size() + packs.size());
    for (const fs::path& p : ggufs) {
        if (const auto info = parse::numbered_shard(os::path_utf8(p.filename()), ".gguf");
            info && info->total > 1 && info->index > 1) {
            if (first_shard_keys.contains(split_key(*info))) continue;
        }
        primary.push_back(p);
    }
    for (const fs::path& p : packs) {
        primary.push_back(p);
    }
    std::sort(primary.begin(), primary.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
    });
    return primary;
}

[[noreturn]] void throw_ambiguous_checkpoint(const std::filesystem::path& root,
                                             std::vector<std::filesystem::path>& choices,
                                             std::string_view hint) {
    namespace fs = std::filesystem;
    std::sort(choices.begin(), choices.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a) < os::path_utf8(b);
    });
    std::string list;
    for (std::size_t i = 0; i < choices.size(); ++i) {
        if (i > 0) list += ", ";
        std::error_code ec;
        const fs::path rel = fs::relative(choices[i], root, ec);
        list += os::path_utf8(ec || rel.empty() ? choices[i].filename() : rel);
    }
    throw std::runtime_error("ambiguous model directory " + os::path_utf8(root) +
                             ": found multiple checkpoints (" + list + "); " + std::string(hint));
}

bool section_has_gguf_magic(const pack::Section& sec) noexcept {
    return sec.bytes >= 4 && sec.data != nullptr && std::memcmp(sec.data, "GGUF", 4) == 0;
}

void validate_split_gguf_metadata(const std::vector<const gguf::File*>& shards,
                                  bool allow_partial_trailing = false) {
    if (shards.size() <= 1) return;
    const uint64_t expected_count = static_cast<uint64_t>(shards.size());
    std::optional<uint64_t> declared_split_count;
    uint64_t total_tensors = 0;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const gguf::File& gf = *shards[i];
        total_tensors += static_cast<uint64_t>(gf.tensors().size());
        if (const auto sc = gf.kv_u64("split.count")) {
            const bool count_ok =
                allow_partial_trailing
                    ? (*sc >= expected_count &&
                       (!declared_split_count.has_value() || *sc == *declared_split_count))
                    : (*sc == expected_count);
            if (*sc > std::numeric_limits<uint32_t>::max() || !count_ok) {
                throw std::runtime_error("split GGUF " + os::path_utf8(gf.path()) +
                                         ": split.count mismatch (expected " +
                                         std::to_string(declared_split_count.value_or(expected_count)) +
                                         ", got " + std::to_string(*sc) + ")");
            }
            if (!declared_split_count.has_value()) declared_split_count = *sc;
        }
        if (const auto sn = gf.kv_u64("split.no")) {
            if (*sn > std::numeric_limits<uint32_t>::max() || *sn != static_cast<uint64_t>(i)) {
                throw std::runtime_error("split GGUF " + os::path_utf8(gf.path()) +
                                         ": split.no mismatch (expected " + std::to_string(i) +
                                         ", got " + std::to_string(*sn) + ")");
            }
        }
    }
    if (const auto tc = shards.front()->kv_u64("split.tensors.count")) {
        const bool tensors_ok =
            allow_partial_trailing ? (*tc >= total_tensors) : (*tc == total_tensors);
        if (*tc > std::numeric_limits<uint32_t>::max() || !tensors_ok) {
            throw std::runtime_error("split GGUF " + os::path_utf8(shards.front()->path()) +
                                     ": split.tensors.count mismatch (expected " +
                                     std::to_string(total_tensors) + ", got " +
                                     std::to_string(*tc) + ")");
        }
    }
}

}  // namespace

GgufMeta::GgufMeta(std::filesystem::path path_in, std::unique_ptr<pack::File> pack_in,
                   std::unique_ptr<gguf::File> gguf_in)
    : path(std::move(path_in)), pack(std::move(pack_in)), gguf(std::move(gguf_in)) {
    SEPPIA_CHECK(gguf != nullptr, "checkpoint::GgufMeta: null gguf");
}
GgufMeta::~GgufMeta() noexcept = default;
GgufMeta::GgufMeta(GgufMeta&&) noexcept = default;
GgufMeta& GgufMeta::operator=(GgufMeta&& other) noexcept {
    if (this != &other) {
        gguf.reset();
        path = std::move(other.path);
        pack = std::move(other.pack);
        gguf = std::move(other.gguf);
    }
    return *this;
}

bool is_gguf_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    if (has_gguf_extension(path)) return true;
    try {
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < 4) return false;
        const os::FileHandle fh = os::open_readonly(path);
        std::array<std::byte, 4> magic{};
        try {
            os::pread_all(fh, 0, magic.size(), magic.data());
        } catch (...) {
            os::close_file(fh);
            return false;
        }
        os::close_file(fh);
        return std::memcmp(magic.data(), "GGUF", 4) == 0;
    } catch (...) {
        return false;
    }
}

bool is_mmproj_gguf(std::string_view lower_filename) noexcept {
    return lower_filename.ends_with(".gguf") &&
           lower_filename.find("mmproj") != std::string_view::npos;
}

bool is_mtp_sidecar_gguf(std::string_view lower_filename) noexcept {
    if (!lower_filename.ends_with(".gguf")) return false;
    return lower_filename.starts_with("mtp") || lower_filename.ends_with("-mtp.gguf") ||
           lower_filename.ends_with("_mtp.gguf") ||
           lower_filename.find("-mtp-") != std::string_view::npos ||
           lower_filename.find("_mtp_") != std::string_view::npos;
}

bool matches_neural_drafter_prefix(std::string_view lower_filename, bool include_dflash) noexcept {
    for (const auto& [name, kind] : spec::k_kind_names) {
        if (kind == spec::Kind::none || kind == spec::Kind::suffix || kind == spec::Kind::hybrid) {
            continue;
        }
        if (kind == spec::Kind::dflash2) {
            if (include_dflash && lower_filename.starts_with("dflash")) return true;
            continue;
        }
        if (lower_filename.starts_with(name)) return true;
    }
    return false;
}

bool is_sidecar_gguf(std::string_view lower_filename) noexcept {
    if (!lower_filename.ends_with(".gguf")) return false;
    return is_mmproj_gguf(lower_filename) || is_mtp_sidecar_gguf(lower_filename) ||
           matches_neural_drafter_prefix(lower_filename, true) || lower_filename.starts_with("ple");
}

bool is_sidecar_drafter_entry(std::string_view lower_filename, bool is_file) noexcept {
    if (!is_file) return lower_filename == "mtp";
    if (lower_filename == "mtp.safetensors") return true;
    if (!lower_filename.ends_with(".gguf")) return false;
    return is_mtp_sidecar_gguf(lower_filename) || matches_neural_drafter_prefix(lower_filename, false);
}

int sidecar_quant_rank(const std::filesystem::path& path) noexcept {
    const std::string lower = parse::ascii_lower(os::path_utf8(path.filename()));
    if (lower.find("bf16") != std::string::npos) return 0;
    if (lower.find("f16") != std::string::npos) return 1;
    if (lower.find("q8_0") != std::string::npos) return 2;
    if (lower.find("f32") != std::string::npos) return 3;
    return 4;
}

bool is_checkpoint_file(const std::filesystem::path& path) noexcept {
    try {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        if (has_safetensors_extension(path)) return true;
        if (pack::is_pack_file(path)) return true;
        return is_gguf_file(path);
    } catch (...) {
        return false;
    }
}

std::filesystem::path expand_tilde_path(std::string_view raw) {
    namespace fs = std::filesystem;
    if (raw.empty()) return {};
    if (raw == "~" || (raw.size() >= 2 && raw[0] == '~' && (raw[1] == '/' || raw[1] == '\\'))) {
        const fs::path home = os::home_dir();
        if (!home.empty()) {
            return raw.size() == 1 ? home : (home / os::path_from_utf8(raw.substr(2)));
        }
    }
    return os::path_from_utf8(raw);
}

std::string trim_ascii(std::string_view s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

bool is_disabled_env(std::string_view v) {
    if (v.size() != 3 && v.size() != 4) return false;
    const std::string low = parse::ascii_lower(v);
    return low == "off" || low == "none";
}

bool is_explicit_relative_spec(std::string_view raw) noexcept {
    if (raw == "." || raw == "..") return true;
    if (raw.size() >= 2 && raw[0] == '.' && (raw[1] == '/' || raw[1] == '\\')) return true;
    if (raw.size() >= 3 && raw[0] == '.' && raw[1] == '.' && (raw[2] == '/' || raw[2] == '\\')) {
        return true;
    }
    return false;
}

std::vector<std::filesystem::path> seppia_model_roots() {
    namespace fs = std::filesystem;
    std::vector<fs::path> out;
    auto push_unique = [&](fs::path p) {
        if (p.empty()) return;
        std::error_code ec;
        for (const fs::path& existing : out) {
            if (existing == p) return;
            if (fs::exists(existing, ec) && fs::exists(p, ec) && fs::equivalent(existing, p, ec) &&
                !ec) {
                return;
            }
        }
        out.push_back(std::move(p));
    };
    const std::string env_models = trim_ascii(os::env_var("SEPPIA_MODELS"));
    if (!env_models.empty()) {
        if (!is_disabled_env(env_models)) push_unique(expand_tilde_path(env_models));
        return out;
    }
    if (const fs::path home = os::home_dir(); !home.empty()) {
        push_unique(home / ".seppia" / "models");
        push_unique(home / ".cache" / "seppia" / "models");
    }
    return out;
}

std::filesystem::path hf_hub_cache_root() {
    namespace fs = std::filesystem;
    const std::string hub_env = trim_ascii(os::env_var("HF_HUB_CACHE"));
    if (!hub_env.empty()) {
        return is_disabled_env(hub_env) ? fs::path{} : expand_tilde_path(hub_env);
    }
    const std::string hf_home = trim_ascii(os::env_var("HF_HOME"));
    if (!hf_home.empty()) {
        return is_disabled_env(hf_home) ? fs::path{} : (expand_tilde_path(hf_home) / "hub");
    }
    const std::string xdg = trim_ascii(os::env_var("XDG_CACHE_HOME"));
    if (!xdg.empty()) return expand_tilde_path(xdg) / "huggingface" / "hub";
    if (const fs::path home = os::home_dir(); !home.empty()) {
        return home / ".cache" / "huggingface" / "hub";
    }
    return {};
}

std::filesystem::path resolve_hf_hub_entry(const std::filesystem::path& hub_root,
                                           std::string_view spec) {
    namespace fs = std::filesystem;
    if (hub_root.empty() || spec.empty()) return {};
    std::string norm(spec);
    std::replace(norm.begin(), norm.end(), '\\', '/');
    const std::size_t s1 = norm.find('/');
    if (s1 == std::string::npos || s1 == 0 || s1 + 1 >= norm.size()) return {};
    const std::size_t s2 = norm.find('/', s1 + 1);
    const std::string_view org(norm.data(), s1);
    std::string_view repo_rev =
        (s2 == std::string::npos) ? std::string_view(norm).substr(s1 + 1)
                                  : std::string_view(norm).substr(s1 + 1, s2 - s1 - 1);
    const std::string_view subpath =
        (s2 == std::string::npos) ? std::string_view{} : std::string_view(norm).substr(s2 + 1);
    std::string_view repo = repo_rev;
    std::string_view rev = "main";
    if (const std::size_t at = repo_rev.find('@'); at != std::string_view::npos) {
        repo = repo_rev.substr(0, at);
        rev = repo_rev.substr(at + 1);
    }
    if (!is_safe_path_component(org) || !is_safe_path_component(repo) ||
        !is_safe_path_component(rev) || !is_safe_relative_subpath(subpath)) {
        return {};
    }
    const fs::path subpath_fs = subpath.empty() ? fs::path{} : os::path_from_utf8(subpath);
    if (!subpath_fs.empty() && subpath_fs.is_absolute()) return {};

    const fs::path repo_dir =
        hub_root / os::path_from_utf8("models--" + std::string(org) + "--" + std::string(repo));
    std::error_code ec;
    if (!fs::is_directory(repo_dir, ec)) return {};

    fs::path snap_dir;
    const fs::path direct_snap = repo_dir / "snapshots" / os::path_from_utf8(rev);
    if (fs::is_directory(direct_snap, ec) && !ec &&
        (rev != "main" || snapshot_has_model_files(direct_snap))) {
        snap_dir = direct_snap;
    } else {
        ec.clear();
        const fs::path ref_file = repo_dir / "refs" / os::path_from_utf8(rev);
        if (fs::is_regular_file(ref_file, ec) && !ec) {
            const std::string sha = trim_ascii(os::read_text(ref_file));
            if (!is_safe_path_component(sha)) return {};
            const fs::path cand = repo_dir / "snapshots" / os::path_from_utf8(sha);
            ec.clear();
            if (fs::is_directory(cand, ec) && !ec &&
                (rev != "main" || snapshot_has_model_files(cand))) {
                snap_dir = cand;
            }
        }
    }
    ec.clear();
    if (snap_dir.empty() && rev == "main") {
        const fs::path snaps = repo_dir / "snapshots";
        if (fs::is_directory(snaps, ec)) {
            fs::file_time_type best_time{};
            std::string best_name;
            bool have_best = false;
            for (fs::directory_iterator it(snaps, ec), end; !ec && it != end; it.increment(ec)) {
                std::error_code d_ec;
                if (!it->is_directory(d_ec)) continue;
                const fs::path cand = it->path();
                if (!snapshot_has_model_files(cand)) continue;
                if (!subpath_fs.empty()) {
                    std::error_code sub_ec;
                    if (!fs::exists(cand / subpath_fs, sub_ec) || sub_ec) continue;
                }
                const auto wt = it->last_write_time(d_ec);
                const std::string name = os::path_utf8(cand.filename());
                const bool newer =
                    !have_best || (!d_ec && (wt > best_time || (wt == best_time && name > best_name)));
                if (newer) {
                    snap_dir = cand;
                    if (!d_ec) best_time = wt;
                    best_name = name;
                    have_best = true;
                }
            }
        }
    }
    if (snap_dir.empty()) return {};
    const fs::path target = subpath_fs.empty() ? snap_dir : (snap_dir / subpath_fs);
    ec.clear();
    return (fs::exists(target, ec) && !ec) ? target : fs::path{};
}

std::filesystem::path locate_existing_model_root(const std::filesystem::path& input,
                                                 std::vector<std::string>* searched = nullptr) {
    namespace fs = std::filesystem;
    const std::string raw = os::path_utf8(input);
    const fs::path expanded = expand_tilde_path(raw);
    std::error_code ec;
    if (fs::exists(expanded, ec)) return expanded;
    if (expanded.is_absolute() || is_explicit_relative_spec(raw)) return {};

    for (const fs::path& root : seppia_model_roots()) {
        const fs::path cand = root / expanded;
        if (fs::exists(cand, ec)) return cand;
        if (searched) searched->push_back(os::path_utf8(cand));
    }
    const fs::path hf_hub = hf_hub_cache_root();
    if (!hf_hub.empty()) {
        if (const fs::path hf_hit = resolve_hf_hub_entry(hf_hub, raw); !hf_hit.empty()) {
            return hf_hit;
        }
        if (searched && raw.find('/') != std::string::npos) {
            searched->push_back(os::path_utf8(hf_hub));
        }
    }
    return {};
}

std::filesystem::path resolve_model_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (path.empty()) throw std::invalid_argument("model path is empty");
    std::vector<std::string> searched;
    const fs::path located = locate_existing_model_root(path, &searched);
    if (located.empty()) {
        std::string msg = "model path does not exist: " + os::path_utf8(path);
        if (!searched.empty()) {
            msg += " (searched: ";
            for (std::size_t i = 0; i < searched.size(); ++i) {
                if (i > 0) msg += ", ";
                msg += searched[i];
            }
            msg += "; set SEPPIA_MODELS or download to ~/.seppia/models or HF cache)";
        }
        throw std::runtime_error(msg);
    }
    std::error_code ec;
    if (fs::is_regular_file(located, ec)) {
        if (is_gguf_file(located)) {
            if (const auto shard = parse::numbered_shard(os::path_utf8(located.filename()), ".gguf");
                shard && shard->total > 1) {
                const fs::path shard1 = make_gguf_shard_path(located, *shard, 1);
                if (!fs::is_regular_file(shard1, ec)) {
                    const std::optional<uint64_t> split_count = read_gguf_split_count(located);
                    if (!split_count.has_value() || *split_count <= 1) return located;
                    throw std::runtime_error("missing split GGUF shard 1 of " +
                                             std::to_string(shard->total) + ": " +
                                             os::path_utf8(shard1));
                }
                return shard1;
            }
        }
        return located;
    }
    if (!fs::is_directory(located, ec)) {
        throw std::runtime_error("model path is not a regular file or directory: " +
                                 os::path_utf8(located));
    }
    if ((fs::is_regular_file(located / "config.json", ec) ||
         fs::is_regular_file(located / "params.json", ec)) &&
        has_safetensors_in_dir(located)) {
        return located;
    }

    std::vector<fs::path> direct = find_primary_checkpoints_in_dir(located);
    if (direct.size() == 1) return direct.front();
    if (direct.size() > 1) {
        throw_ambiguous_checkpoint(located, direct, "pass the desired checkpoint file directly");
    }

    std::vector<fs::path> nested;
    for (fs::directory_iterator it(located, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code d_ec;
        if (!it->is_directory(d_ec)) continue;
        const std::string name = os::path_utf8(it->path().filename());
        if (name.empty() || name.front() == '.') continue;
        std::vector<fs::path> sub = find_primary_checkpoints_in_dir(it->path());
        nested.insert(nested.end(), std::make_move_iterator(sub.begin()),
                      std::make_move_iterator(sub.end()));
    }
    if (nested.size() == 1) return nested.front();
    if (nested.size() > 1) {
        throw_ambiguous_checkpoint(located, nested,
                                   "pass the desired checkpoint file or subdirectory directly");
    }
    return located;
}

std::filesystem::path try_resolve_model_path(const std::filesystem::path& path) {
    if (path.empty()) return {};
    try {
        return resolve_model_path(path);
    } catch (...) {
        return path;
    }
}

SidecarSearchDirs sidecar_search_dirs(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    SidecarSearchDirs out{};
    if (model_path.empty()) return out;

    const fs::path resolved = try_resolve_model_path(model_path);
    std::error_code ec;
    fs::path abs = fs::weakly_canonical(resolved, ec);
    if (ec || abs.empty()) {
        ec.clear();
        abs = fs::absolute(resolved, ec).lexically_normal();
    }
    const bool is_file = fs::is_regular_file(abs, ec);
    ec.clear();
    if (is_file) out.model_file = abs;
    fs::path dir = fs::is_directory(abs, ec) ? abs : abs.parent_path();
    ec.clear();
    if (dir.empty()) dir = fs::current_path(ec);
    out.primary_dir = dir;
    if (!dir.empty() && dir.has_parent_path() && dir.parent_path() != dir) {
        out.parent_dir = dir.parent_path();
    }
    return out;
}

std::vector<std::filesystem::path> probe_sidecar_ggufs(
    const std::filesystem::path& model_path,
    bool (*matcher)(std::string_view lower_filename) noexcept, bool search_parent) {
    namespace fs = std::filesystem;
    std::vector<fs::path> out;
    if (model_path.empty() || matcher == nullptr) return out;

    const SidecarSearchDirs dirs = sidecar_search_dirs(model_path);
    auto append_dir = [&](const fs::path& dir) {
        if (dir.empty()) return;
        std::error_code ec;
        if (!fs::is_directory(dir, ec) || ec) return;
        std::vector<fs::path> matches;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code f_ec;
            if (!it->is_regular_file(f_ec) || f_ec) continue;
            const fs::path cand = it->path();
            if (!dirs.model_file.empty()) {
                std::error_code eq_ec;
                if (cand == dirs.model_file || (fs::equivalent(cand, dirs.model_file, eq_ec) && !eq_ec)) {
                    continue;
                }
            }
            const std::string lower = parse::ascii_lower(os::path_utf8(cand.filename()));
            if (lower.ends_with(".gguf") && matcher(lower)) {
                matches.push_back(cand);
            }
        }
        std::sort(matches.begin(), matches.end(), [](const fs::path& a, const fs::path& b) {
            const int ra = sidecar_quant_rank(a);
            const int rb = sidecar_quant_rank(b);
            return ra != rb ? (ra < rb)
                            : (os::path_utf8(a.filename()) < os::path_utf8(b.filename()));
        });
        out.insert(out.end(), std::make_move_iterator(matches.begin()),
                   std::make_move_iterator(matches.end()));
    };

    append_dir(dirs.primary_dir);
    if (search_parent && !dirs.parent_dir.empty()) {
        append_dir(dirs.parent_dir);
    }
    return out;
}

std::optional<GgufMeta> open_gguf_meta(const std::filesystem::path& resolved) {
    if (pack::is_pack_file(resolved)) {
        auto pf = std::make_unique<pack::File>(resolved);
        if (const pack::Section* gsec = pf->find_section("gguf");
            gsec != nullptr && section_has_gguf_magic(*gsec)) {
            auto gf = std::make_unique<gguf::File>(
                gguf::File::open_slice(gsec->mapped, gsec->offset, gsec->bytes));
            return GgufMeta(resolved, std::move(pf), std::move(gf));
        }
        return std::nullopt;
    }
    if (is_gguf_file(resolved)) {
        return GgufMeta(resolved, nullptr, std::make_unique<gguf::File>(resolved));
    }
    return std::nullopt;
}

std::optional<Meta> try_read_meta(const std::filesystem::path& path,
                                  std::span<const std::string_view> meta_files) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec) || ec) return std::nullopt;

    const auto validate_json = [](const fs::path& src, const std::string& text) {
        try {
            (void)parse::json_checked<nlohmann::json>(text);
        } catch (const nlohmann::json::exception& e) {
            throw std::runtime_error("checkpoint: invalid JSON in " + os::path_utf8(src) + ": " +
                                     e.what());
        }
    };

    if (fs::is_regular_file(path, ec) && !ec) {
        if (pack::is_pack_file(path)) {
            auto pf = std::make_unique<pack::File>(path);
            if (const pack::Section* gsec = pf->find_section("gguf");
                gsec != nullptr && section_has_gguf_magic(*gsec)) {
                auto gf = std::make_unique<gguf::File>(
                    gguf::File::open_slice(gsec->mapped, gsec->offset, gsec->bytes));
                return Meta(GgufMeta(path, std::move(pf), std::move(gf)));
            }
            for (const std::string_view name : meta_files) {
                if (const pack::Section* sec = pf->find_section(name); sec != nullptr) {
                    std::string text(reinterpret_cast<const char*>(sec->data),
                                     static_cast<std::size_t>(sec->bytes));
                    validate_json(path, text);
                    return Meta(JsonMeta{path, std::move(text)});
                }
            }
            return std::nullopt;
        }
        if (is_gguf_file(path)) {
            return Meta(GgufMeta(path, nullptr, std::make_unique<gguf::File>(path)));
        }
        const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
        for (const std::string_view name : meta_files) {
            const fs::path cand = dir / os::path_from_utf8(name);
            ec.clear();
            if (fs::is_regular_file(cand, ec) && !ec) {
                std::string text = os::read_text(cand);
                validate_json(cand, text);
                return Meta(JsonMeta{dir, std::move(text)});
            }
        }
        return std::nullopt;
    }

    ec.clear();
    if (!fs::is_directory(path, ec) || ec) return std::nullopt;
    for (const std::string_view name : meta_files) {
        const fs::path cand = path / os::path_from_utf8(name);
        ec.clear();
        if (fs::is_regular_file(cand, ec) && !ec) {
            std::string text = os::read_text(cand);
            validate_json(cand, text);
            return Meta(JsonMeta{path, std::move(text)});
        }
    }
    return std::nullopt;
}

Meta read_meta(const std::filesystem::path& path, std::span<const std::string_view> meta_files) {
    if (auto meta = try_read_meta(path, meta_files)) return std::move(*meta);
    throw std::runtime_error("checkpoint metadata not found: " + os::path_utf8(path));
}

std::optional<std::string> read_optional_meta_text(const std::filesystem::path& resolved,
                                                   std::string_view filename) {
    if (pack::is_pack_file(resolved)) {
        const pack::File pf(resolved);
        const pack::Section* sec = pf.find_section(filename);
        if (sec == nullptr) {
            sec = pf.find_section("tokenizer/" + std::string(filename));
        }
        if (sec != nullptr) {
            return std::string(reinterpret_cast<const char*>(sec->data),
                               static_cast<std::size_t>(sec->bytes));
        }
    }
    if (const auto path = find_meta_file(resolved, filename)) return os::read_text(*path);
    return std::nullopt;
}

std::optional<std::filesystem::path> find_meta_file(const std::filesystem::path& resolved,
                                                    std::string_view filename) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const bool is_dir = fs::is_directory(resolved, ec);
    ec.clear();
    fs::path abs = fs::absolute(resolved, ec).lexically_normal();
    if (ec || abs.empty()) abs = resolved;
    const fs::path dir = is_dir ? abs : abs.parent_path();
    const fs::path fname = os::path_from_utf8(filename);
    if (!dir.empty()) {
        ec.clear();
        const fs::path candidate = dir / fname;
        if (fs::is_regular_file(candidate, ec) && !ec) {
            return candidate;
        }
        const bool allow_parent = !is_dir || has_safetensors_in_dir(dir);
        if (allow_parent && dir.has_parent_path() && dir.parent_path() != dir) {
            ec.clear();
            const fs::path parent_candidate = dir.parent_path() / fname;
            if (fs::is_regular_file(parent_candidate, ec) && !ec) {
                return parent_candidate;
            }
        }
    }
    return std::nullopt;
}

FingerprintSources collect_fingerprint_sources(const std::filesystem::path& model_path,
                                               bool allow_partial_trailing) {
    namespace fs = std::filesystem;
    FingerprintSources out;
    std::error_code ec;
    fs::path resolved = model_path;
    if (!locate_existing_model_root(model_path).empty()) {
        resolved = resolve_model_path(model_path);
    }
    if (pack::is_pack_file(resolved)) {
        const pack::File pf(resolved);
        out.pack_ids.push_back(pf.pack_id());
        for (uint8_t p = 0; p < pf.part_count(); ++p) {
            out.files.push_back(pf.part_file(p).path());
        }
        return out;
    }
    if (is_gguf_file(resolved)) {
        out.files = probe_split_gguf_all(resolved, allow_partial_trailing);
        return out;
    }
    if (fs::is_regular_file(resolved, ec)) {
        if (has_safetensors_extension(resolved) ||
            parse::ends_with_icase(os::path_utf8(resolved.filename()), ".safetensors.index.json")) {
            out.files = safetensors::source_paths(resolved);
            return out;
        }
        out.files.push_back(resolved);
        return out;
    }
    if (fs::is_directory(resolved, ec)) {
        bool has_index = false;
        std::vector<fs::path> shards;
        std::vector<fs::path> meta;
        std::vector<fs::path> fallback;
        for (const auto& entry : fs::directory_iterator(resolved, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string fname = os::path_utf8(entry.path().filename());
            const std::string ext = parse::ascii_lower(os::path_utf8(entry.path().extension()));
            if (parse::ends_with_icase(fname, ".safetensors.index.json")) {
                has_index = true;
            } else if (ext == ".safetensors") {
                shards.push_back(entry.path());
            } else if (fname == "config.json" || fname == "params.json" || fname == "tekken.json") {
                meta.push_back(entry.path());
            } else if (!fname.starts_with('.')) {
                fallback.push_back(entry.path());
            }
        }
        if (has_index) {
            out.files = safetensors::source_paths(resolved);
            std::sort(meta.begin(), meta.end());
            out.files.insert(out.files.end(), meta.begin(), meta.end());
            return out;
        }
        if (!shards.empty()) {
            out.files = std::move(shards);
            out.files.insert(out.files.end(), std::make_move_iterator(meta.begin()),
                             std::make_move_iterator(meta.end()));
        } else if (!meta.empty()) {
            out.files = std::move(meta);
            out.files.insert(out.files.end(), std::make_move_iterator(fallback.begin()),
                             std::make_move_iterator(fallback.end()));
        } else {
            out.files = std::move(fallback);
        }
        std::sort(out.files.begin(), out.files.end(), [](const fs::path& a, const fs::path& b) {
            return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
        });
    }
    return out;
}

Bundle::Bundle() noexcept = default;

Bundle::Bundle(const std::filesystem::path& path)
    : Bundle(path, std::span<const std::filesystem::path>{}, BundleOptions{}) {}

Bundle::Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path)
    : Bundle(path,
             extra_path.empty() ? std::span<const std::filesystem::path>{}
                                : std::span<const std::filesystem::path>(&extra_path, 1),
             BundleOptions{}) {}

Bundle::Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths,
               BundleOptions options)
    : path_(resolve_model_path(path)) {
    bool has_extra = false;
    for (const std::filesystem::path& extra : extra_paths) {
        if (!extra.empty()) {
            has_extra = true;
            break;
        }
    }
    std::vector<std::filesystem::path> loaded_sources;
    auto add_once = [&](const std::filesystem::path& p, bool is_primary, bool external,
                        bool allow_override, bool allow_partial_trailing) {
        const std::filesystem::path key = canonical_file_key(p);
        if (std::find(loaded_sources.begin(), loaded_sources.end(), key) != loaded_sources.end()) {
            return;
        }
        add_source(p, is_primary, external, allow_override, allow_partial_trailing);
        loaded_sources.push_back(key);
    };
    add_once(path_, true, false, false, options.allow_override && has_extra);
    for (const std::filesystem::path& extra : extra_paths) {
        if (extra.empty()) continue;
        add_once(resolve_model_path(extra), false, true, options.allow_override, false);
    }
}

Bundle::~Bundle() noexcept = default;
Bundle::Bundle(Bundle&&) noexcept = default;
Bundle& Bundle::operator=(Bundle&&) noexcept = default;

void Bundle::add_source(const std::filesystem::path& source_path, bool is_primary, bool external,
                        bool allow_override, bool allow_partial_trailing) {
    if (pack::is_pack_file(source_path)) {
        auto pf = std::make_unique<pack::File>(source_path);
        const pack::Section* gsec = pf->find_section("gguf");
        const bool has_gguf = (gsec != nullptr && section_has_gguf_magic(*gsec));
        if (is_primary) {
            container_ = has_gguf ? weights::Container::gguf : weights::Container::safetensors;
        }
        packs_.push_back(std::move(pf));
        if (has_gguf) {
            auto gf = std::make_unique<gguf::File>(
                gguf::File::open_slice(gsec->mapped, gsec->offset, gsec->bytes));
            std::vector<std::string_view> seen;
            register_gguf(std::move(gf), external, allow_override, seen);
        }
        return;
    }

    if (is_gguf_file(source_path)) {
        if (is_primary) container_ = weights::Container::gguf;
        const std::vector<std::filesystem::path> shards =
            probe_split_gguf_all(source_path, allow_partial_trailing);
        check_shard_headroom(shards.size());
        std::vector<const gguf::File*> opened;
        opened.reserve(shards.size());
        std::vector<std::string_view> seen;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            auto gf = std::make_unique<gguf::File>(shards[i]);
            opened.push_back(gf.get());
            register_gguf(std::move(gf), external || i > 0, allow_override, seen);
        }
        validate_split_gguf_metadata(opened, allow_partial_trailing);
        return;
    }

    if (is_primary) container_ = weights::Container::safetensors;
    register_safetensors(std::make_unique<safetensors::Bundle>(source_path), external,
                         allow_override);
}

void Bundle::register_gguf(std::unique_ptr<gguf::File> gf, bool external, bool allow_override,
                           std::vector<std::string_view>& source_seen) {
    std::unordered_set<std::string_view> seen_set(source_seen.begin(), source_seen.end());
    tensors_.reserve(tensors_.size() + gf->tensors().size());
    tensor_gguf_owner_.reserve(tensor_gguf_owner_.size() + gf->tensors().size());
    index_.reserve(index_.size() + gf->tensors().size());

    const gguf::File* raw_gf = gf.get();
    for (const gguf::TensorInfo& t : gf->tensors()) {
        if (!seen_set.insert(t.name).second) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": duplicate tensor " +
                                     t.name);
        }
        TensorInfo info{
            .name = t.name,
            .storage = t.storage,
            .source_container = weights::Container::gguf,
            .shape = t.ne,
            .data = t.data,
            .file_offset = t.file_offset,
            .bytes = t.bytes,
            .file_path = gf->path(),
            .mapped = gf->mapped_file(),
            .external = external,
        };
        if (const auto it = index_.find(info.name); it != index_.end()) {
            if (!allow_override) {
                throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                         ": duplicate tensor " + info.name);
            }
            tensors_[it->second] = std::move(info);
            tensor_gguf_owner_[it->second] = raw_gf;
        } else {
            index_.emplace(info.name, tensors_.size());
            tensors_.push_back(std::move(info));
            tensor_gguf_owner_.push_back(raw_gf);
        }
        source_seen.push_back(t.name);
    }
    gguf_files_.push_back(std::move(gf));
}

void Bundle::register_safetensors(std::unique_ptr<safetensors::Bundle> sb, bool external,
                                  bool allow_override) {
    const std::vector<std::string> all_names = sb->names();
    tensors_.reserve(tensors_.size() + all_names.size());
    tensor_gguf_owner_.reserve(tensor_gguf_owner_.size() + all_names.size());
    index_.reserve(index_.size() + all_names.size());

    StringMap<std::size_t> skipped_dtypes;
    for (const std::string& name : all_names) {
        const safetensors::Entry entry = sb->require(name);
        if (!entry->storage) {
            ++skipped_dtypes[entry->dtype_name];
            continue;
        }
        TensorInfo info{
            .name = entry->name,
            .storage = *entry->storage,
            .source_container = weights::Container::safetensors,
            .shape = entry->shape,
            .data = entry->data,
            .file_offset = entry->file_offset,
            .bytes = entry->bytes,
            .file_path = entry.file->path(),
            .mapped = entry.file->mapped_file(),
            .external = external,
        };
        if (const auto it = index_.find(info.name); it != index_.end()) {
            if (!allow_override) {
                throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                         ": duplicate tensor " + info.name);
            }
            tensors_[it->second] = std::move(info);
            tensor_gguf_owner_[it->second] = nullptr;
        } else {
            index_.emplace(info.name, tensors_.size());
            tensors_.push_back(std::move(info));
            tensor_gguf_owner_.push_back(nullptr);
        }
    }
    if (!skipped_dtypes.empty()) {
        std::vector<std::string_view> dtypes;
        dtypes.reserve(skipped_dtypes.size());
        for (const auto& [dtype, count] : skipped_dtypes) {
            (void)count;
            dtypes.push_back(dtype);
        }
        std::sort(dtypes.begin(), dtypes.end());
        for (const std::string_view dtype : dtypes) {
            const std::size_t count = skipped_dtypes.find(dtype)->second;
            log::warn("checkpoint " + os::path_utf8(path_) + ": skipped " + std::to_string(count) +
                      " tensor(s) with unsupported safetensors dtype " + std::string(dtype));
        }
    }
    safetensors_bundles_.push_back(std::move(sb));
}

std::vector<std::string_view> Bundle::names() const {
    std::vector<std::string_view> out;
    out.reserve(tensors_.size());
    for (const TensorInfo& t : tensors_) out.push_back(t.name);
    return out;
}

const TensorInfo* Bundle::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& Bundle::require(std::string_view name) const {
    const TensorInfo* t = find(name);
    if (!t) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": missing tensor " +
                                 std::string(name));
    }
    return *t;
}

const gguf::File* Bundle::gguf_of(std::string_view tensor_name) const noexcept {
    const auto it = index_.find(tensor_name);
    return it == index_.end() ? nullptr : tensor_gguf_owner_[it->second];
}

bool Bundle::verify_all_packs() const {
    for (const auto& pf : packs_) {
        if (!pf->verify_all()) return false;
    }
    return true;
}

std::vector<std::array<uint8_t, 32>> Bundle::pack_ids() const {
    std::vector<std::array<uint8_t, 32>> out;
    out.reserve(packs_.size());
    for (const auto& pf : packs_) {
        out.push_back(pf->pack_id());
    }
    return out;
}

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": tensor " +
                                 std::string(name) + " size mismatch (got " +
                                 std::to_string(dst_bytes) + ", need " + std::to_string(t.bytes) +
                                 ")");
    }
    if (t.bytes > 0) std::memcpy(dst, t.data, t.bytes);
}

std::vector<std::byte> Bundle::read_bytes(std::string_view name) const {
    const TensorInfo& t = require(name);
    std::vector<std::byte> out(t.bytes);
    if (t.bytes > 0) std::memcpy(out.data(), t.data, t.bytes);
    return out;
}

std::size_t TensorInfo::numel() const {
    std::size_t n = 1;
    for (const int64_t d : shape) {
        if (d <= 0) throw std::runtime_error("checkpoint: non-positive dimension in " + name);
        const auto u = static_cast<std::size_t>(d);
        if (n > std::numeric_limits<std::size_t>::max() / u) {
            throw std::overflow_error("checkpoint: element count overflow in " + name);
        }
        n *= u;
    }
    return n;
}

std::vector<float> Bundle::read_f32(std::string_view name) const {
    const TensorInfo& t = require(name);
    const std::size_t numel = t.numel();
    return decode_scalar_f32(t.storage, t.data, t.bytes, numel,
                             "checkpoint " + os::path_utf8(path_) + ": tensor " + t.name,
                             t.source_container == weights::Container::safetensors);
}

}  // namespace seppia::weights::checkpoint

namespace seppia::weights {
namespace {

constexpr bool is_scalar_fp8_storage(Storage type) noexcept {
    return type == Storage::fp8_e4m3 || type == Storage::fp8_e5m2 ||
           type == Storage::fp8_e8m0;
}

constexpr bool supports_dequant_row_f32(Storage type) noexcept {
    switch (type) {
        case Storage::q4_0:
        case Storage::q4_1:
        case Storage::q5_0:
        case Storage::q5_1:
        case Storage::q8_0:
        case Storage::q2_0:
        case Storage::q2_k:
        case Storage::q3_k:
        case Storage::q4_k:
        case Storage::q5_k:
        case Storage::q6_k:
        case Storage::iq1_s:
        case Storage::iq1_m:
        case Storage::iq2_xxs:
        case Storage::iq2_xs:
        case Storage::iq2_s:
        case Storage::iq3_xxs:
        case Storage::iq3_s:
        case Storage::iq4_nl:
        case Storage::iq4_xs:
        case Storage::mxfp4:
        case Storage::nvfp4_ggml:
        case Storage::mxfp8_ggml:
            return true;
        default:
            return false;
    }
}

}  // namespace

float read_gguf_nvfp4_dense_scale(const checkpoint::Bundle& bundle, std::string_view weight_name) {
    const std::string sc_name = gguf_nvfp4_scale_name(weight_name);
    if (sc_name.empty() || !bundle.contains(sc_name)) return 1.0f;
    const float s = read_scalar_f32(bundle, sc_name);
    SEPPIA_CHECK(std::isfinite(s) && s > 0.0f,
                 "read_gguf_nvfp4_dense_scale: scale must be finite and > 0 for " + sc_name);
    return s;
}

std::vector<float> read_gguf_nvfp4_expert_scales(const checkpoint::Bundle& bundle,
                                                 std::string_view weight_name, int num_experts,
                                                 bool required) {
    SEPPIA_CHECK(num_experts > 0, "read_gguf_nvfp4_expert_scales: num_experts must be positive");
    const std::string sc_name = gguf_nvfp4_scale_name(weight_name);
    std::vector<float> raw;
    if (!sc_name.empty() && bundle.contains(sc_name)) {
        raw = bundle.read_f32(sc_name);
        const auto experts_u = static_cast<std::size_t>(num_experts);
        if (raw.size() != 1u && raw.size() != experts_u) {
            throw std::runtime_error("read_gguf_nvfp4_expert_scales: NVFP4 scale tensor '" +
                                     sc_name + "' has length " + std::to_string(raw.size()) +
                                     " (expected 1 or " + std::to_string(num_experts) + ")");
        }
    } else if (required) {
        const std::string expect_name =
            sc_name.empty() ? (std::string(weight_name) + ".scale") : sc_name;
        throw std::runtime_error("read_gguf_nvfp4_expert_scales: missing NVFP4 scale tensor '" +
                                 expect_name + "' for '" + std::string(weight_name) + "'");
    }
    std::vector<float> out(static_cast<std::size_t>(num_experts));
    resolve_nvfp4_factors(raw, num_experts, out);
    return out;
}

bool has_modelopt_nvfp4_experts(const checkpoint::Bundle& bundle, std::string_view experts_prefix) {
    const std::string p(experts_prefix);
    const checkpoint::TensorInfo* gw = bundle.find(p + "0.gate_proj.weight");
    const checkpoint::TensorInfo* gs = bundle.find(p + "0.gate_proj.weight_scale");
    const checkpoint::TensorInfo* gs2 = bundle.find(p + "0.gate_proj.weight_scale_2");
    return gw != nullptr && gs != nullptr && gs2 != nullptr &&
           gw->storage == Storage::u8 &&
           gs->storage == Storage::fp8_e4m3 &&
           weights::is_float_storage(gs2->storage);
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   const checkpoint::TensorInfo& info,
                                   float global_scale) {
    if (weights::is_float_storage(info.storage) ||
        (info.source_container == weights::Container::safetensors &&
         is_scalar_fp8_storage(info.storage))) {
        return bundle.read_f32(info.name);
    }

    if (is_scalar_fp8_storage(info.storage)) {
        const std::size_t numel = info.numel();
        std::vector<std::byte> owned;
        const std::byte* src = info.data;
        if (src == nullptr && info.bytes > 0) {
            owned.resize(info.bytes);
            bundle.read_bytes(info.name, owned.data(), owned.size());
            src = owned.data();
        }
        return decode_scalar_f32(info.storage, src, info.bytes, numel,
                                 "read_tensor_f32: " + info.name, true);
    }

    if (!supports_dequant_row_f32(info.storage)) {
        throw std::runtime_error("read_tensor_f32: unsupported storage for " + info.name);
    }
    if (info.shape.empty()) {
        throw std::runtime_error("read_tensor_f32: quantized tensor has empty shape: " + info.name);
    }
    const bool is_gguf = (info.source_container == weights::Container::gguf);
    const int64_t raw_cols = is_gguf ? info.shape.front() : info.shape.back();
    if (raw_cols <= 0 || raw_cols > std::numeric_limits<int>::max()) {
        throw std::runtime_error("read_tensor_f32: invalid quantized row width for " + info.name);
    }
    const std::size_t cols = static_cast<std::size_t>(raw_cols);
    std::size_t rows = 1;
    const std::size_t dim_begin = is_gguf ? 1u : 0u;
    const std::size_t dim_end = is_gguf ? info.shape.size() : (info.shape.size() - 1u);
    for (std::size_t d = dim_begin; d < dim_end; ++d) {
        const int64_t dim = info.shape[d];
        if (dim <= 0 ||
            rows > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim)) {
            throw std::runtime_error("read_tensor_f32: invalid quantized row count for " + info.name);
        }
        rows *= static_cast<std::size_t>(dim);
    }
    const auto row_bytes = weights::storage_bytes(info.storage, cols, 1);
    const auto total_bytes = weights::storage_bytes(info.storage, cols, rows);
    if (!row_bytes.has_value() || !total_bytes.has_value() || info.bytes != *total_bytes) {
        throw std::runtime_error("read_tensor_f32: quantized byte size mismatch for " + info.name);
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::overflow_error("read_tensor_f32: element count overflow for " + info.name);
    }

    std::vector<std::byte> owned;
    const std::byte* src = info.data;
    if (src == nullptr && info.bytes > 0) {
        owned.resize(info.bytes);
        bundle.read_bytes(info.name, owned.data(), owned.size());
        src = owned.data();
    }

    std::vector<float> out(rows * cols);
    const int cols_i = static_cast<int>(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        dequant_row_f32(info.storage, src + r * *row_bytes, cols_i, out.data() + r * cols,
                        global_scale);
    }
    return out;
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   std::string_view name,
                                   float global_scale) {
    return read_tensor_f32(bundle, bundle.require(name), global_scale);
}

std::vector<float> read_norm_f32(const checkpoint::Bundle& bundle, std::string_view name,
                                 std::size_t count, bool add_one) {
    const auto& t = bundle.require(name);
    SEPPIA_CHECK(count == 0 || count == t.numel(), "norm shape mismatch for " + t.name);
    auto vals = read_tensor_f32(bundle, t);
    if (add_one) {
        for (auto& v : vals) v += 1.0f;
    }
    return vals;
}

}  // namespace seppia::weights
