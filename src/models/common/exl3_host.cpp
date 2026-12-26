#include "models/common/exl3_host.h"

#include "core/check.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::model {

bool has_exl3_module(const checkpoint::Bundle& bundle, std::string_view stem) {
    const std::string s(stem);
    return bundle.contains(s + ".trellis") && bundle.contains(s + ".suh") &&
           bundle.contains(s + ".svh");
}

weights::Exl3Codebook detect_exl3_codebook(const checkpoint::Bundle& bundle,
                                           std::string_view stem) {
    const std::string s(stem);
    if (bundle.contains(s + ".mcg")) return weights::Exl3Codebook::mcg;
    if (bundle.contains(s + ".mul1")) return weights::Exl3Codebook::mul1;
    return weights::Exl3Codebook::inst3;
}

int parse_exl3_trellis_bits(const checkpoint::TensorInfo& tr, int rows, int cols,
                            std::string_view tag) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 128) == 0,
                 "exl3 load: shape must be multiples of 128 for " + std::string(tag));
    SEPPIA_CHECK(tr.storage == weights::Storage::i16,
                 "exl3 load: trellis must be I16 for " + std::string(tag));
    SEPPIA_CHECK(tr.shape.size() == 3,
                 "exl3 load: trellis must be 3D [K/16, N/16, 16*bits] for " + std::string(tag));
    const int64_t kt = cols / 16;
    const int64_t nt = rows / 16;
    SEPPIA_CHECK(tr.shape[0] == kt && tr.shape[1] == nt && tr.shape[2] > 0 && tr.shape[2] <= 16 * 8 &&
                     (tr.shape[2] % 16) == 0,
                 "exl3 load: trellis shape mismatch for " + std::string(tag));
    const int bits = static_cast<int>(tr.shape[2] / 16);
    SEPPIA_CHECK(is_supported_exl3_bits(bits),
                 "exl3 load: unsupported bitrate " + std::to_string(bits) + " for " +
                     std::string(tag));
    const std::size_t expect_bytes = exl3_trellis_bytes(rows, cols, bits);
    SEPPIA_CHECK(tr.bytes == expect_bytes,
                 "exl3 load: trellis byte size mismatch for " + std::string(tag));
    return bits;
}

void check_exl3_vec(const checkpoint::TensorInfo& t, int expect_len, std::string_view tag) {
    SEPPIA_CHECK(t.storage == weights::Storage::f16,
                 "exl3 load: suh/svh must be F16 for " + std::string(tag));
    SEPPIA_CHECK(t.shape.size() == 1 && t.shape[0] == static_cast<int64_t>(expect_len),
                 "exl3 load: suh/svh must be 1D [" + std::to_string(expect_len) + "] for " +
                     std::string(tag));
    SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(expect_len) * sizeof(uint16_t),
                 "exl3 load: suh/svh size mismatch for " + std::string(tag));
}

weights::Dense exl3_dense_layout(const checkpoint::Bundle& bundle, std::string_view stem,
                                 int rows, int cols) {
    const std::string s(stem);
    const auto& tr = bundle.require(s + ".trellis");
    const auto& suh = bundle.require(s + ".suh");
    const auto& svh = bundle.require(s + ".svh");
    const int bits = parse_exl3_trellis_bits(tr, rows, cols, stem);
    check_exl3_vec(suh, cols, s + ".suh");
    check_exl3_vec(svh, rows, s + ".svh");
    const weights::Exl3Codebook cb = detect_exl3_codebook(bundle, stem);
    weights::Dense out{};
    out.rows = rows;
    out.cols = cols;
    out.group_elems = 128;
    out.format = weights::DenseFormat::exl3;
    out.exl3_bits = static_cast<uint8_t>(bits);
    out.exl3_codebook = static_cast<uint8_t>(cb);
    out.exl3_flags = weights::k_exl3_flag_strips;
    return out;
}

void check_mul1_multiplier(const checkpoint::TensorInfo& t) {
    if (t.storage != weights::Storage::i32 || !t.shape.empty() || t.bytes != 4 || !t.data) {
        throw std::invalid_argument("exl3: expected scalar I32 multiplier for " + t.name);
    }
    uint32_t mult = 0;
    std::memcpy(&mult, t.data, sizeof(mult));
    if (mult != 0x83dcd12du) {
        throw std::invalid_argument("exl3: wrong mul1 multiplier for " + t.name);
    }
}

int mul1_tile_words(const checkpoint::TensorInfo& t, int inputs, int outputs) {
    if (inputs <= 0 || outputs <= 0 || inputs % 128 || outputs % 128 ||
        t.storage != weights::Storage::i16 || t.shape.size() != 3 ||
        t.shape[0] != inputs / 16 || t.shape[1] != outputs / 16 ||
        (t.shape[2] != 56 && t.shape[2] != 64 && t.shape[2] != 80 && t.shape[2] != 128) ||
        t.bytes != static_cast<std::size_t>(inputs / 16) * (outputs / 16) * t.shape[2] * 2) {
        throw std::invalid_argument("exl3: invalid mul1 trellis " + t.name);
    }
    return static_cast<int>(t.shape[2] / 2);
}

}  // namespace seppia::model
