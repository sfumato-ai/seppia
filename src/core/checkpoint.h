#pragma once

#include "core/gguf.h"
#include "core/safetensors.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::checkpoint {

bool is_gguf_file(const std::filesystem::path& path);
std::filesystem::path resolve_model_path(const std::filesystem::path& path);

struct TensorInfo {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    std::filesystem::path file_path;
    const os::MappedFile* mapped = nullptr;
    bool external = false;
};

class Bundle {
  public:
    explicit Bundle(const std::filesystem::path& path);
    Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path);
    Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths);
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;
    Bundle(Bundle&&) noexcept = default;
    Bundle& operator=(Bundle&&) noexcept = default;

    weights::Container container() const noexcept { return container_; }
    const std::filesystem::path& path() const noexcept { return path_; }
    std::size_t size() const noexcept { return tensors_.size(); }
    std::vector<std::string_view> names() const;

    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

    const gguf::File* gguf() const noexcept {
        return gguf_files_.empty() ? nullptr : gguf_files_.front().get();
    }
    const std::vector<std::unique_ptr<gguf::File>>& gguf_files() const noexcept {
        return gguf_files_;
    }
    const safetensors::Bundle* safetensors() const noexcept { return safetensors_.get(); }

  private:
    void add_gguf_file(const std::filesystem::path& file_path, bool external);

    std::filesystem::path path_;
    weights::Container container_ = weights::Container::safetensors;
    std::unique_ptr<safetensors::Bundle> safetensors_;
    std::vector<std::unique_ptr<gguf::File>> gguf_files_;
    std::vector<const gguf::File*> tensor_gguf_;
    std::vector<TensorInfo> tensors_;
    safetensors::StringMap<std::size_t> index_;
};

}  // namespace seppia::checkpoint
