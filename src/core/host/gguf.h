#pragma once

#include "core/host/os.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace seppia::gguf {

inline constexpr uint32_t k_version_v3 = 3;
inline constexpr std::size_t k_default_alignment = 32;

struct StringHash {
    using is_transparent = void;

    std::size_t operator()(std::string_view s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

template <class V>
using StringMap = std::unordered_map<std::string, V, StringHash, std::equal_to<>>;

enum class ValueType : uint32_t {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

struct Array {
    ValueType elem_type = ValueType::uint8;
    std::variant<
        std::vector<uint8_t>,
        std::vector<int8_t>,
        std::vector<uint16_t>,
        std::vector<int16_t>,
        std::vector<uint32_t>,
        std::vector<int32_t>,
        std::vector<float>,
        std::vector<bool>,
        std::vector<std::string>,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<Array>
    > data;

    std::size_t size() const noexcept;
};

struct Value {
    ValueType type = ValueType::uint8;
    std::variant<
        uint8_t,
        int8_t,
        uint16_t,
        int16_t,
        uint32_t,
        int32_t,
        float,
        bool,
        std::string,
        uint64_t,
        int64_t,
        double,
        Array
    > data;
};

std::optional<weights::Storage> storage_from_ggml_type(uint32_t ggml_type) noexcept;
struct TensorInfo {
    std::string name;
    weights::Storage storage = weights::Storage::f32;
    uint32_t ggml_type = 0;
    std::vector<int64_t> ne;
    const std::byte* data = nullptr;
    uint64_t rel_offset = 0;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;

    std::size_t numel() const;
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
    uint32_t version() const noexcept { return version_; }
    std::size_t alignment() const noexcept { return alignment_; }
    uint64_t data_offset() const noexcept { return data_offset_; }

    const StringMap<Value>& kv() const noexcept { return kv_; }
    const Value* find_kv(std::string_view key) const noexcept;
    std::optional<std::string_view> kv_string(std::string_view key) const noexcept;
    std::optional<uint64_t> kv_u64(std::string_view key) const noexcept;
    std::optional<int64_t> kv_i64(std::string_view key) const noexcept;
    std::optional<double> kv_f64(std::string_view key) const noexcept;
    std::optional<bool> kv_bool(std::string_view key) const noexcept;
    const Array* kv_array(std::string_view key) const noexcept;
    const std::vector<std::string>* kv_string_array(std::string_view key) const noexcept;
    const std::vector<int32_t>* kv_i32_array(std::string_view key) const noexcept;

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
    uint32_t version_ = 0;
    std::size_t alignment_ = k_default_alignment;
    uint64_t data_offset_ = 0;
    StringMap<Value> kv_;
    std::vector<TensorInfo> tensors_;
    StringMap<std::size_t> index_;
};

}  // namespace seppia::gguf
