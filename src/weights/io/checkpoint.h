#pragma once

#include "weights/io/gguf.h"
#include "weights/io/safetensors.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::weights::pack {
class PackFile;
}  // namespace seppia::weights::pack

namespace seppia::weights::checkpoint {

bool is_gguf_file(const std::filesystem::path& path);
bool is_mmproj_gguf(std::string_view lower_filename) noexcept;
bool is_mtp_sidecar_gguf(std::string_view lower_filename) noexcept;
bool is_sidecar_gguf(std::string_view lower_filename) noexcept;
bool is_sidecar_drafter_entry(std::string_view lower_filename, bool is_file) noexcept;
bool is_checkpoint_file(const std::filesystem::path& path) noexcept;
int sidecar_quant_rank(const std::filesystem::path& path) noexcept;
std::filesystem::path resolve_model_path(const std::filesystem::path& path);
std::filesystem::path try_resolve_model_path(const std::filesystem::path& path);

struct SidecarSearchDirs {
    std::filesystem::path primary_dir;
    std::filesystem::path parent_dir;
    std::filesystem::path model_file;
};

SidecarSearchDirs sidecar_search_dirs(const std::filesystem::path& model_path);

std::vector<std::filesystem::path> discover_sidecar_ggufs(
    const std::filesystem::path& model_path,
    bool (*matcher)(std::string_view lower_filename) noexcept,
    bool search_parent = true);

struct GgufMeta {
    std::filesystem::path path;
    std::unique_ptr<pack::PackFile> pack;
    std::unique_ptr<gguf::File> gguf;

    GgufMeta(std::filesystem::path path_in, std::unique_ptr<pack::PackFile> pack_in,
             std::unique_ptr<gguf::File> gguf_in);
    ~GgufMeta() noexcept;
    GgufMeta(const GgufMeta&) = delete;
    GgufMeta& operator=(const GgufMeta&) = delete;
    GgufMeta(GgufMeta&&) noexcept;
    GgufMeta& operator=(GgufMeta&&) noexcept;

    const gguf::File& operator*() const noexcept { return *gguf; }
    const gguf::File* operator->() const noexcept { return gguf.get(); }
};

struct JsonMeta {
    std::filesystem::path path;
    std::string text;
};

using Meta = std::variant<GgufMeta, JsonMeta>;

inline constexpr std::array<std::string_view, 1> k_default_meta_files = {"config.json"};

std::optional<GgufMeta> open_gguf_meta(const std::filesystem::path& resolved);

std::optional<Meta> try_read_meta(
    const std::filesystem::path& path,
    std::span<const std::string_view> meta_files = k_default_meta_files);

Meta read_meta(const std::filesystem::path& path,
               std::span<const std::string_view> meta_files = k_default_meta_files);

std::optional<std::string> read_optional_meta_text(const std::filesystem::path& resolved,
                                                   std::string_view filename);

std::optional<std::filesystem::path> find_meta_file(const std::filesystem::path& resolved,
                                                    std::string_view filename);

struct FingerprintSources {
    std::vector<std::filesystem::path> files;
    std::vector<std::array<uint8_t, 32>> pack_ids;
};

FingerprintSources collect_fingerprint_sources(const std::filesystem::path& model_path,
                                               bool allow_partial_trailing = false);

struct TensorInfo {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    weights::Container source_container = weights::Container::safetensors;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    std::filesystem::path file_path;
    const os::MappedFile* mapped = nullptr;
    bool external = false;

    std::size_t numel() const;
};

struct BundleOptions {
    bool allow_override = false;
};

class Bundle {
  public:
    Bundle() noexcept;
    explicit Bundle(const std::filesystem::path& path);
    Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path);
    Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths,
           BundleOptions options = {});
    ~Bundle() noexcept;
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;
    Bundle(Bundle&&) noexcept;
    Bundle& operator=(Bundle&&) noexcept;

    weights::Container container() const noexcept { return container_; }
    const std::filesystem::path& path() const noexcept { return path_; }
    std::size_t size() const noexcept { return tensors_.size(); }
    std::span<const TensorInfo> tensors() const noexcept { return tensors_; }
    std::vector<std::string_view> names() const;

    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

    const gguf::File* gguf() const noexcept {
        return container_ == weights::Container::gguf && !gguf_files_.empty()
                   ? gguf_files_.front().get()
                   : nullptr;
    }
    const gguf::File* gguf_of(std::string_view tensor_name) const noexcept;
    const std::vector<std::unique_ptr<gguf::File>>& gguf_files() const noexcept {
        return gguf_files_;
    }
    const safetensors::Bundle* safetensors() const noexcept {
        return safetensors_bundles_.empty() ? nullptr : safetensors_bundles_.front().get();
    }
    const pack::PackFile* pack() const noexcept {
        return packs_.empty() ? nullptr : packs_.front().get();
    }
    bool verify_all_packs() const;
    std::vector<std::array<uint8_t, 32>> pack_ids() const;

  private:
    void add_source(const std::filesystem::path& source_path, bool is_primary, bool external,
                    bool allow_override, bool allow_partial_trailing = false);
    void register_gguf(std::unique_ptr<gguf::File> gf, bool external, bool allow_override,
                       std::vector<std::string_view>& source_seen);
    void register_safetensors(std::unique_ptr<safetensors::Bundle> sb, bool external,
                              bool allow_override);

    std::filesystem::path path_;
    weights::Container container_ = weights::Container::safetensors;
    std::vector<std::unique_ptr<pack::PackFile>> packs_;
    std::vector<std::unique_ptr<safetensors::Bundle>> safetensors_bundles_;
    std::vector<std::unique_ptr<gguf::File>> gguf_files_;
    std::vector<TensorInfo> tensors_;
    std::vector<const gguf::File*> tensor_gguf_owner_;
    safetensors::StringMap<std::size_t> index_;
};

}  // namespace seppia::weights::checkpoint
