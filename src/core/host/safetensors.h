#pragma once

#include "core/host/os.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::safetensors {

struct StringHash {
    using is_transparent = void;

    std::size_t operator()(std::string_view s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

template <class V>
using StringMap = std::unordered_map<std::string, V, StringHash, std::equal_to<>>;

std::optional<weights::Storage> parse_dtype(std::string_view dtype_name) noexcept;
std::string_view dtype_name_of(weights::Storage storage);

struct TensorInfo {
    std::string name;
    std::string dtype_name;
    std::optional<weights::Storage> storage;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;

    std::size_t numel() const;
    weights::Storage require_storage() const;
};

class File {
  public:
    explicit File(const std::filesystem::path& path);
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&&) noexcept = default;
    File& operator=(File&&) noexcept = default;

    const std::filesystem::path& path() const noexcept { return mapped_.path(); }
    const os::MappedFile* mapped_file() const noexcept { return &mapped_; }
    std::size_t file_size() const noexcept { return mapped_.size(); }
    uint64_t data_offset() const noexcept { return data_offset_; }
    const StringMap<std::string>& metadata() const noexcept { return metadata_; }
    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    std::vector<std::string> names() const;

    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

    void advise_sequential() const noexcept { mapped_.advise_sequential(); }
    void advise_dontneed(const std::byte* ptr = nullptr, std::size_t bytes = 0) const noexcept;

  private:
    os::MappedFile mapped_;
    uint64_t data_offset_ = 0;
    StringMap<std::string> metadata_;
    std::vector<TensorInfo> tensors_;
    StringMap<std::size_t> index_;
};

struct Entry {
    const File* file = nullptr;
    const TensorInfo* tensor = nullptr;

    explicit operator bool() const noexcept { return tensor != nullptr; }
    const TensorInfo* operator->() const noexcept { return tensor; }
    const TensorInfo& operator*() const noexcept { return *tensor; }
};

class Bundle {
  public:
    explicit Bundle(const std::filesystem::path& path);
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;
    Bundle(Bundle&&) noexcept = default;
    Bundle& operator=(Bundle&&) noexcept = default;

    const std::filesystem::path& path() const noexcept { return path_; }
    const std::vector<std::unique_ptr<File>>& files() const noexcept { return files_; }
    std::size_t size() const noexcept { return index_.size(); }
    std::vector<std::string> names() const;

    Entry find(std::string_view name) const noexcept;
    Entry require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return static_cast<bool>(find(name)); }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

  private:
    std::filesystem::path path_;
    std::vector<std::unique_ptr<File>> files_;
    StringMap<Entry> index_;
};

struct WriteTensor {
    std::string name;
    weights::Storage storage = weights::Storage::f32;
    std::vector<int64_t> shape;
    std::span<const std::byte> data;
};

void write_file(const std::filesystem::path& path,
                std::span<const WriteTensor> tensors,
                const StringMap<std::string>& metadata = {});

}  // namespace seppia::safetensors
