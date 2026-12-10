#include "core/host/os.h"
#include "core/host/checkpoint.h"

#include "core/host/parse.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace seppia::checkpoint {

bool is_gguf_file(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (!fs::is_regular_file(path)) return false;
    if (parse::ascii_lower(os::path_utf8(path.extension())) == ".gguf") return true;
    std::ifstream in(path, std::ios::binary);
    char magic[4]{};
    return in.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

namespace {

constexpr std::size_t k_max_gguf_shards = 256;

bool parse_decimal(std::string_view sv, std::size_t& out) noexcept {
    if (sv.empty() || sv.size() > 5) return false;
    std::size_t v = 0;
    for (const char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + static_cast<std::size_t>(ch - '0');
    }
    out = v;
    return true;
}

std::filesystem::path canonical_key(const std::filesystem::path& p) {
    std::error_code ec;
    auto c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    return std::filesystem::absolute(p, ec).lexically_normal();
}

std::vector<std::filesystem::path> discover_split_gguf_siblings(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (parse::ascii_lower(os::path_utf8(path.extension())) != ".gguf") return {};
    const std::string stem = os::path_utf8(path.stem());
    const std::size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 2) return {};

    const std::string_view total_sv(stem.data() + of_pos + 4, stem.size() - (of_pos + 4));
    std::size_t total = 0;
    if (!parse_decimal(total_sv, total) || total < 2 || total > k_max_gguf_shards) return {};

    const std::size_t width = total_sv.size();
    if (of_pos < width + 1 || stem[of_pos - width - 1] != '-') return {};
    const std::string_view idx_sv(stem.data() + of_pos - width, width);
    std::size_t idx = 0;
    if (!parse_decimal(idx_sv, idx) || idx != 1) return {};

    const std::string prefix = stem.substr(0, of_pos - width - 1);
    const std::string ext = os::path_utf8(path.extension());
    const fs::path parent = path.parent_path();

    std::vector<fs::path> siblings;
    for (std::size_t shard = 2; shard <= total; ++shard) {
        std::string num = std::to_string(shard);
        if (num.size() < width) num.insert(0, width - num.size(), '0');
        fs::path cand = parent / (prefix + "-" + num + "-of-" + std::string(total_sv) + ext);
        if (fs::is_regular_file(cand)) siblings.push_back(std::move(cand));
    }
    return siblings;
}

}  // namespace

Bundle::Bundle(const std::filesystem::path& path)
    : Bundle(path, std::span<const std::filesystem::path>{}) {}

Bundle::Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path)
    : Bundle(path, extra_path.empty() ? std::span<const std::filesystem::path>{}
                                      : std::span<const std::filesystem::path>(&extra_path, 1)) {}

Bundle::Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths)
    : path_(path) {
    if (is_gguf_file(path)) {
        container_ = weights::Container::gguf;
        std::vector<std::filesystem::path> loaded;
        const auto add_unique = [&](const std::filesystem::path& p, bool external) {
            const auto key = canonical_key(p);
            if (std::find(loaded.begin(), loaded.end(), key) != loaded.end()) return;
            add_gguf_file(p, external);
            loaded.push_back(key);
        };
        add_unique(path, false);
        for (const auto& sib : discover_split_gguf_siblings(path)) add_unique(sib, true);
        for (const auto& extra : extra_paths) {
            if (!extra.empty()) add_unique(extra, true);
        }
        return;
    }

    for (const auto& extra : extra_paths) {
        if (!extra.empty()) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                     ": extra GGUF paths require a GGUF checkpoint");
        }
    }

    container_ = weights::Container::safetensors;
    safetensors_ = std::make_unique<safetensors::Bundle>(path);
    const std::vector<std::string> all_names = safetensors_->names();
    tensors_.reserve(all_names.size());
    index_.reserve(all_names.size());
    for (const std::string& name : all_names) {
        const safetensors::Entry entry = safetensors_->require(name);
        if (!entry->storage) continue;
        TensorInfo info{
            .name = entry->name,
            .storage = *entry->storage,
            .shape = entry->shape,
            .data = entry->data,
            .file_offset = entry->file_offset,
            .bytes = entry->bytes,
            .file_path = entry.file->path(),
            .mapped = entry.file->mapped_file(),
            .external = false,
        };
        index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }
}

void Bundle::add_gguf_file(const std::filesystem::path& file_path, bool external) {
    auto gf = std::make_unique<gguf::File>(file_path);
    tensors_.reserve(tensors_.size() + gf->tensors().size());
    tensor_gguf_.reserve(tensor_gguf_.size() + gf->tensors().size());
    index_.reserve(index_.size() + gf->tensors().size());
    for (const gguf::TensorInfo& t : gf->tensors()) {
        if (index_.contains(t.name)) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": duplicate tensor " +
                                     t.name);
        }
        TensorInfo info{
            .name = t.name,
            .storage = t.storage,
            .shape = t.ne,
            .data = t.data,
            .file_offset = t.file_offset,
            .bytes = t.bytes,
            .file_path = gf->path(),
            .mapped = gf->mapped_file(),
            .external = external,
        };
        index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
        tensor_gguf_.push_back(gf.get());
    }
    gguf_files_.push_back(std::move(gf));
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

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": tensor " + std::string(name) +
                                 " size mismatch (got " + std::to_string(dst_bytes) + ", need " +
                                 std::to_string(t.bytes) + ")");
    }
    if (t.bytes > 0) std::memcpy(dst, t.data, t.bytes);
}

std::vector<std::byte> Bundle::read_bytes(std::string_view name) const {
    const TensorInfo& t = require(name);
    std::vector<std::byte> out(t.bytes);
    if (t.bytes > 0) std::memcpy(out.data(), t.data, t.bytes);
    return out;
}

std::vector<float> Bundle::read_f32(std::string_view name) const {
    if (!gguf_files_.empty()) {
        const auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": missing tensor " +
                                     std::string(name));
        }
        return tensor_gguf_[it->second]->read_f32(name);
    }
    return safetensors_->read_f32(name);
}

}  // namespace seppia::checkpoint
