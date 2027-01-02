#include "tier/disk.h"

#include "core/fault.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "tier/budget.h"
#include "tier/prefix.h"
#include "tier/state.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier::disk {
namespace {

constexpr std::array<char, 4> k_magic = {'S', 'P', 'K', 'V'};
constexpr uint32_t k_version = 6;
constexpr std::size_t k_header_bytes = 128;
constexpr std::size_t k_header_meta_bytes = 112;
static_assert(k_header_bytes == 128);
constexpr std::size_t k_image_digest_bytes = 40;
constexpr char k_warm_prefix_suffix[] = ".warm.kv";
constexpr uint64_t k_max_tokens = uint64_t{1} << 22;
constexpr uint64_t k_max_drafter_context_tokens = uint64_t{1} << 20;
constexpr uint64_t k_max_runtime_metadata = uint64_t{1} << 20;
constexpr uint64_t k_max_image_digests = uint64_t{1} << 16;
constexpr std::size_t k_direct_io_min_bytes = std::size_t{64} << 10;
constexpr std::size_t k_direct_io_chunk_bytes = std::size_t{4} << 20;
constexpr std::size_t k_restore_chunk_bytes = std::size_t{16} << 20;
constexpr std::size_t k_max_pending_evicted_ids = 65536;

bool is_hex16(std::string_view s) noexcept {
    if (s.size() != 16) return false;
    for (const char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

bool has_seppia_kv_filename(std::string_view name) noexcept {
    if (name.ends_with(k_warm_prefix_suffix)) {
        name.remove_suffix(sizeof(k_warm_prefix_suffix) - 1);
    } else if (name.ends_with(".kv")) {
        name.remove_suffix(3);
    } else {
        return false;
    }
    return name.size() == 33 && name[16] == '_' && is_hex16(name.substr(0, 16)) &&
           is_hex16(name.substr(17, 16));
}

enum class WriteStatus : uint8_t { ok, io_error, budget_exceeded, enospc, unsupported_direct, aborted };

bool is_no_space_errno(int err) noexcept {
    return err == ENOSPC
#ifdef EDQUOT
           || err == EDQUOT
#endif
        ;
}

struct FileHeader {
    Fingerprint fingerprint{};
    uint64_t token_count = 0;
    uint64_t drafter_context_count = 0;
    uint64_t runtime_metadata_count = 0;
    uint64_t image_digest_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t last_used_tick = 0;
    uint64_t tenant_ns = 0;
    uint64_t meta_checksum = 0;
    uint64_t payload_checksum = 0;
};

std::array<std::byte, k_header_bytes> encode_header(const FileHeader& h) noexcept {
    std::array<std::byte, k_header_bytes> buf{};
    std::memcpy(buf.data(), k_magic.data(), 4);
    math::store_le<uint32_t>(buf.data() + 4, k_version);
    math::store_le<uint64_t>(buf.data() + 8, h.fingerprint.model_hash);
    math::store_le<uint64_t>(buf.data() + 16, h.fingerprint.policy_hash);
    math::store_le<uint64_t>(buf.data() + 24, h.fingerprint.edit_hash);
    math::store_le<uint64_t>(buf.data() + 32, h.fingerprint.drafter_hash);
    math::store_le<uint32_t>(buf.data() + 40, static_cast<uint32_t>(h.fingerprint.kv_format));
    math::store_le<uint32_t>(buf.data() + 44, h.fingerprint.layout_version);
    math::store_le<uint32_t>(buf.data() + 48, h.fingerprint.kv_page_tokens);
    math::store_le<uint32_t>(buf.data() + 52, static_cast<uint32_t>(h.fingerprint.recurrent_state_dtype));
    math::store_le<uint64_t>(buf.data() + 56, h.token_count);
    math::store_le<uint64_t>(buf.data() + 64, h.drafter_context_count);
    math::store_le<uint64_t>(buf.data() + 72, h.runtime_metadata_count);
    math::store_le<uint64_t>(buf.data() + 80, h.image_digest_count);
    math::store_le<uint64_t>(buf.data() + 88, h.payload_bytes);
    math::store_le<uint64_t>(buf.data() + 96, h.last_used_tick);
    math::store_le<uint64_t>(buf.data() + 104, h.tenant_ns);
    math::store_le<uint64_t>(buf.data() + 112, h.meta_checksum);
    math::store_le<uint64_t>(buf.data() + 120, h.payload_checksum);
    return buf;
}

std::optional<FileHeader> decode_header(std::span<const std::byte, k_header_bytes> buf) noexcept {
    if (std::memcmp(buf.data(), k_magic.data(), 4) != 0) return std::nullopt;
    if (math::load_le<uint32_t>(buf.data() + 4) != k_version) return std::nullopt;

    FileHeader h{};
    h.fingerprint.model_hash = math::load_le<uint64_t>(buf.data() + 8);
    h.fingerprint.policy_hash = math::load_le<uint64_t>(buf.data() + 16);
    h.fingerprint.edit_hash = math::load_le<uint64_t>(buf.data() + 24);
    h.fingerprint.drafter_hash = math::load_le<uint64_t>(buf.data() + 32);
    const uint32_t raw_kv_format = math::load_le<uint32_t>(buf.data() + 40);
    if (raw_kv_format >= kv::k_format_count) return std::nullopt;
    h.fingerprint.kv_format = static_cast<kv::Format>(raw_kv_format);
    h.fingerprint.layout_version = math::load_le<uint32_t>(buf.data() + 44);
    h.fingerprint.kv_page_tokens = math::load_le<uint32_t>(buf.data() + 48);
    const uint32_t raw_rec_dtype = math::load_le<uint32_t>(buf.data() + 52);
    if (raw_rec_dtype >= k_recurrent_state_dtype_names.size()) return std::nullopt;
    h.fingerprint.recurrent_state_dtype = static_cast<RecurrentStateDtype>(raw_rec_dtype);
    h.token_count = math::load_le<uint64_t>(buf.data() + 56);
    h.drafter_context_count = math::load_le<uint64_t>(buf.data() + 64);
    h.runtime_metadata_count = math::load_le<uint64_t>(buf.data() + 72);
    h.image_digest_count = math::load_le<uint64_t>(buf.data() + 80);
    h.payload_bytes = math::load_le<uint64_t>(buf.data() + 88);
    h.last_used_tick = math::load_le<uint64_t>(buf.data() + 96);
    h.tenant_ns = math::load_le<uint64_t>(buf.data() + 104);
    h.meta_checksum = math::load_le<uint64_t>(buf.data() + 112);
    h.payload_checksum = math::load_le<uint64_t>(buf.data() + 120);
    return h;
}

uint64_t hash_meta_checksum(const std::byte* header, std::span<const std::byte> body) noexcept {
    math::Checksum64 checksum{};
    checksum.update(header, k_header_meta_bytes);
    checksum.update(body.data(), body.size());
    return checksum.finish();
}

uint64_t fingerprint_digest(const Fingerprint& fp) noexcept {
    uint64_t h = math::hash_combine(0x9e3779b97f4a7c15ULL, fp.model_hash);
    h = math::hash_combine(h, fp.policy_hash);
    h = math::hash_combine(h, fp.edit_hash);
    h = math::hash_combine(h, fp.drafter_hash);
    h = math::hash_combine(h, static_cast<uint64_t>(fp.kv_format));
    h = math::hash_combine(h, static_cast<uint64_t>(fp.layout_version));
    h = math::hash_combine(h, static_cast<uint64_t>(fp.kv_page_tokens));
    h = math::hash_combine(h, static_cast<uint64_t>(fp.recurrent_state_dtype));
    return h;
}

uint64_t hash_entry_key(std::span<const int32_t> tokens, uint64_t tenant_ns,
                        std::span<const ImageDigest> images) noexcept {
    uint64_t h = math::fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
    h = math::hash_combine(h, static_cast<uint64_t>(tokens.size()));
    if (tenant_ns != 0) h = math::hash_combine(h, tenant_ns);
    for (const ImageDigest& img : images) {
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.start_token)));
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.token_count)));
        for (uint64_t w : img.sha256) h = math::hash_combine(h, w);
    }
    return h;
}

std::array<std::byte, k_image_digest_bytes> encode_image_digest(const ImageDigest& img) noexcept {
    std::array<std::byte, k_image_digest_bytes> buf{};
    math::store_le<uint32_t>(buf.data() + 0, static_cast<uint32_t>(img.start_token));
    math::store_le<uint32_t>(buf.data() + 4, static_cast<uint32_t>(img.token_count));
    for (std::size_t i = 0; i < 4; ++i) {
        math::store_le<uint64_t>(buf.data() + 8 + i * 8, img.sha256[i]);
    }
    return buf;
}

ImageDigest decode_image_digest(std::span<const std::byte, k_image_digest_bytes> buf) noexcept {
    ImageDigest img{};
    img.start_token = static_cast<int32_t>(math::load_le<uint32_t>(buf.data() + 0));
    img.token_count = static_cast<int32_t>(math::load_le<uint32_t>(buf.data() + 4));
    for (std::size_t i = 0; i < 4; ++i) {
        img.sha256[i] = math::load_le<uint64_t>(buf.data() + 8 + i * 8);
    }
    return img;
}

struct HostBuffer {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;
    ~HostBuffer() noexcept {
        if (ptr != nullptr) os::free_host(ptr, bytes);
    }
};

struct OwnedFile {
    os::FileHandle handle = os::k_invalid_file;
    ~OwnedFile() noexcept {
        if (handle != os::k_invalid_file) os::close_file(handle);
    }
};

std::vector<std::byte> serialize_meta_prefix(const FileHeader& header, const Entry& entry) {
    const std::size_t tokens_bytes = entry.tokens.size() * sizeof(int32_t);
    const std::size_t draft_bytes = entry.drafter_context.size() * sizeof(int32_t);
    const std::size_t runtime_bytes = entry.runtime_metadata.size() * sizeof(int32_t);
    const std::size_t image_bytes = entry.image_digests.size() * k_image_digest_bytes;
    std::vector<std::byte> out(k_header_bytes + tokens_bytes + draft_bytes + runtime_bytes +
                               image_bytes);

    std::size_t offset = 0;
    const auto raw_header = encode_header(header);
    std::memcpy(out.data() + offset, raw_header.data(), raw_header.size());
    offset += raw_header.size();
    if (tokens_bytes > 0) {
        std::memcpy(out.data() + offset, entry.tokens.data(), tokens_bytes);
        offset += tokens_bytes;
    }
    if (draft_bytes > 0) {
        std::memcpy(out.data() + offset, entry.drafter_context.data(), draft_bytes);
        offset += draft_bytes;
    }
    if (runtime_bytes > 0) {
        std::memcpy(out.data() + offset, entry.runtime_metadata.data(), runtime_bytes);
        offset += runtime_bytes;
    }
    for (const ImageDigest& img : entry.image_digests) {
        const auto raw_img = encode_image_digest(img);
        std::memcpy(out.data() + offset, raw_img.data(), raw_img.size());
        offset += raw_img.size();
    }
    math::store_le<uint64_t>(
        out.data() + 112,
        hash_meta_checksum(out.data(), {out.data() + k_header_bytes, out.size() - k_header_bytes}));
    return out;
}

template <class FillPayloadFn>
WriteStatus write_direct_file(const std::filesystem::path& tmp_path,
                              std::span<const std::byte> meta_prefix,
                              std::size_t payload_bytes, FillPayloadFn&& fill_payload,
                              bool patch_checksum, uint64_t& checksum_out,
                              std::exception_ptr& cb_err) {
    const std::size_t total_bytes = meta_prefix.size() + payload_bytes;
    if (total_bytes == 0) return WriteStatus::io_error;
    const std::size_t align = os::DirectWriter::k_align_bytes;
    const std::size_t prealloc = math::align_up(total_bytes, align);
    const std::size_t buf_bytes = std::min(prealloc, k_direct_io_chunk_bytes);

    os::DirectWriter writer(tmp_path, prealloc);
    HostBuffer buf{static_cast<std::byte*>(os::alloc_host(buf_bytes)), buf_bytes};
    if (buf.ptr == nullptr) return WriteStatus::io_error;

    os::AlignedBuffer first_block;
    if (patch_checksum) first_block = os::AlignedBuffer(align, align);
    math::Checksum64 checksum{};

    std::size_t payload_pos = 0;
    std::size_t pos = 0;
    while (pos < total_bytes) {
        const std::size_t take = std::min(buf_bytes, total_bytes - pos);
        if (fault::should_fail(fault::Point::disk_enospc, pos + take)) {
            return WriteStatus::enospc;
        }
        if (fault::should_fail(fault::Point::disk_torn_write, pos + take)) {
            return WriteStatus::budget_exceeded;
        }
        std::size_t filled = 0;
        if (pos < meta_prefix.size()) {
            const std::size_t m_take = std::min(take, meta_prefix.size() - pos);
            std::memcpy(buf.ptr, meta_prefix.data() + pos, m_take);
            filled += m_take;
        }
        if (filled < take) {
            const std::size_t p_take = take - filled;
            bool ok = false;
            try {
                ok = fill_payload(payload_pos, buf.ptr + filled, p_take);
            } catch (...) {
                cb_err = std::current_exception();
                return WriteStatus::aborted;
            }
            if (!ok) return WriteStatus::aborted;
            if (patch_checksum) checksum.update(buf.ptr + filled, p_take);
            payload_pos += p_take;
            filled += p_take;
        }
        const std::size_t aligned_take = math::align_up(take, align);
        if (aligned_take > take) {
            std::memset(buf.ptr + take, 0, aligned_take - take);
        }
        if (patch_checksum && pos == 0) {
            std::memcpy(first_block.data(), buf.ptr, align);
        }
        writer.write_at(pos, buf.ptr, aligned_take);
        writer.flush_range(pos, aligned_take);
        pos += take;
    }
    if (patch_checksum) {
        checksum_out = checksum.finish();
        math::store_le<uint64_t>(first_block.as<std::byte>() + 120, checksum_out);
        writer.write_at(0, first_block.data(), align);
        writer.flush_range(0, align);
    }
    writer.truncate_and_close(total_bytes);
    return WriteStatus::ok;
}

template <class FillPayloadFn>
WriteStatus write_buffered_file(const std::filesystem::path& tmp_path,
                                std::span<const std::byte> meta_prefix,
                                std::size_t payload_bytes, FillPayloadFn&& fill_payload,
                                bool patch_checksum, uint64_t& checksum_out,
                                std::exception_ptr& cb_err) {
    std::FILE* fp = os::open_temp_file_exclusive(tmp_path);
    if (fp == nullptr) return WriteStatus::io_error;
    std::size_t written = 0;
    WriteStatus st = WriteStatus::ok;
    auto write_span = [&](std::span<const std::byte> s) {
        if (s.empty() || st != WriteStatus::ok) return;
        const std::size_t next_written = written + s.size();
        if (fault::should_fail(fault::Point::disk_enospc, next_written)) {
            st = WriteStatus::enospc;
        } else if (fault::should_fail(fault::Point::disk_torn_write, next_written)) {
            const std::size_t partial = s.size() / 2;
            if (partial > 0) (void)std::fwrite(s.data(), 1, partial, fp);
            st = WriteStatus::budget_exceeded;
        } else {
            errno = 0;
            if (std::fwrite(s.data(), 1, s.size(), fp) != s.size()) {
                st = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
            } else {
                written = next_written;
            }
        }
    };
    write_span(meta_prefix);

    math::Checksum64 checksum{};
    if (st == WriteStatus::ok && payload_bytes > 0) {
        const std::size_t chunk_cap = std::min(payload_bytes, k_direct_io_chunk_bytes);
        std::vector<std::byte> chunk_buf;
        try {
            chunk_buf.resize(chunk_cap);
        } catch (const std::bad_alloc&) {
            st = WriteStatus::io_error;
        }
        std::size_t payload_pos = 0;
        while (st == WriteStatus::ok && payload_pos < payload_bytes) {
            const std::size_t p_take = std::min(chunk_cap, payload_bytes - payload_pos);
            bool ok = false;
            try {
                ok = fill_payload(payload_pos, chunk_buf.data(), p_take);
            } catch (...) {
                cb_err = std::current_exception();
                st = WriteStatus::aborted;
                break;
            }
            if (!ok) {
                st = WriteStatus::aborted;
                break;
            }
            if (patch_checksum) checksum.update(chunk_buf.data(), p_take);
            write_span(std::span<const std::byte>(chunk_buf.data(), p_take));
            payload_pos += p_take;
        }
    }

    if (st == WriteStatus::ok && patch_checksum) {
        checksum_out = checksum.finish();
        std::array<std::byte, 8> cs_buf{};
        math::store_le<uint64_t>(cs_buf.data(), checksum_out);
        errno = 0;
        if (std::fseek(fp, 120, SEEK_SET) != 0 ||
            std::fwrite(cs_buf.data(), 1, cs_buf.size(), fp) != cs_buf.size()) {
            st = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
        }
    }
    if (st == WriteStatus::ok) {
        errno = 0;
        if (std::fflush(fp) != 0) {
            st = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
        }
    }
    if (st == WriteStatus::ok) {
        try {
            os::sync_file(fp, tmp_path);
        } catch (const std::exception&) {
            st = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
        }
    }
    errno = 0;
    if (std::fclose(fp) != 0 && st == WriteStatus::ok) {
        st = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
    }
    return st;
}

class DiskWrite {
  public:
    DiskWrite(std::filesystem::path target, std::atomic<bool>& direct_io_supported)
        : target_(std::move(target)),
          tmp_path_(os::unique_temp_path(target_)),
          direct_io_supported_(direct_io_supported) {}

    ~DiskWrite() noexcept { cleanup_temp(); }

    DiskWrite(const DiskWrite&) = delete;
    DiskWrite& operator=(const DiskWrite&) = delete;

    template <class FillPayloadFn>
    WriteStatus stage(FileHeader& header, const Entry& entry, std::size_t payload_bytes,
                      FillPayloadFn&& fill_payload, bool patch_checksum) {
        if (fault::should_fail(fault::Point::disk_eio, payload_bytes)) {
            perf::state().note("tier_disk_io_error", "disk KV write failed with I/O error");
            return WriteStatus::io_error;
        }
        const std::vector<std::byte> meta_prefix = serialize_meta_prefix(header, entry);
        WriteStatus status = WriteStatus::unsupported_direct;
        uint64_t computed_checksum = header.payload_checksum;
        std::exception_ptr cb_err{};
        const bool try_direct = (meta_prefix.size() + payload_bytes >= k_direct_io_min_bytes) &&
                                direct_io_supported_.load(std::memory_order_acquire);
        if (try_direct) {
            try {
                errno = 0;
                status = write_direct_file(tmp_path_, meta_prefix, payload_bytes, fill_payload,
                                           patch_checksum, computed_checksum, cb_err);
            } catch (const os::IoError& err) {
                switch (err.kind()) {
                    case os::IoErrorClass::enospc:
                        status = WriteStatus::enospc;
                        break;
                    case os::IoErrorClass::unsupported_direct:
                        direct_io_supported_.store(false, std::memory_order_release);
                        status = WriteStatus::unsupported_direct;
                        break;
                    case os::IoErrorClass::io_error:
                        status = WriteStatus::io_error;
                        break;
                }
            } catch (const std::exception&) {
                status = is_no_space_errno(errno) ? WriteStatus::enospc : WriteStatus::io_error;
            }
            if (cb_err) {
                cleanup_temp();
                std::rethrow_exception(cb_err);
            }
            if (status == WriteStatus::aborted) {
                cleanup_temp();
                return WriteStatus::aborted;
            }
            if (status == WriteStatus::enospc) {
                cleanup_temp();
                perf::state().note("tier_disk_enospc", "disk KV write hit ENOSPC/EDQUOT");
                return WriteStatus::enospc;
            }
            if (status == WriteStatus::budget_exceeded) {
                cleanup_temp();
                return WriteStatus::budget_exceeded;
            }
            if (status == WriteStatus::io_error) {
                cleanup_temp();
                perf::state().note("tier_disk_io_error", "disk KV direct write failed with I/O error");
                return WriteStatus::io_error;
            }
            if (status != WriteStatus::ok) cleanup_temp();
        }
        if (status != WriteStatus::ok) {
            status = write_buffered_file(tmp_path_, meta_prefix, payload_bytes, fill_payload,
                                         patch_checksum, computed_checksum, cb_err);
            if (cb_err) {
                cleanup_temp();
                std::rethrow_exception(cb_err);
            }
            if (status == WriteStatus::aborted) {
                cleanup_temp();
                return WriteStatus::aborted;
            }
            if (status == WriteStatus::enospc) {
                cleanup_temp();
                perf::state().note("tier_disk_enospc", "disk KV buffered write hit ENOSPC/EDQUOT");
                return WriteStatus::enospc;
            }
            if (status != WriteStatus::ok) {
                cleanup_temp();
                if (status == WriteStatus::io_error) {
                    perf::state().note("tier_disk_io_error",
                                       "disk KV buffered write failed with I/O error");
                }
                return status;
            }
        }
        if (patch_checksum) header.payload_checksum = computed_checksum;
        staged_ = true;
        return WriteStatus::ok;
    }

    bool commit() noexcept {
        if (!staged_) return false;
        try {
            os::atomic_replace(tmp_path_, target_, false);
            committed_ = true;
            staged_ = false;
            return true;
        } catch (const std::exception&) {
            cleanup_temp();
            return false;
        }
    }

    void discard() noexcept { cleanup_temp(); }

  private:
    void cleanup_temp() noexcept {
        if (!committed_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
        }
        staged_ = false;
    }

    std::filesystem::path target_;
    std::filesystem::path tmp_path_;
    std::atomic<bool>& direct_io_supported_;
    bool staged_ = false;
    bool committed_ = false;
};

bool read_payload_direct(const std::filesystem::path& path, uint64_t offset_bytes,
                         std::span<std::byte> out) {
    bool is_direct = false;
    OwnedFile file{os::open_direct_readonly(path, is_direct)};
    const auto file_size = os::file_size_bytes(file.handle);
    if (!file_size.has_value() || offset_bytes > *file_size ||
        out.size() > *file_size - offset_bytes) {
        return false;
    }
    if (!is_direct) {
        os::pread_all(file.handle, offset_bytes, out.size(), out.data());
        return true;
    }
    const std::size_t align = os::DirectWriter::k_align_bytes;
    const std::size_t aligned_start =
        (static_cast<std::size_t>(offset_bytes) / align) * align;
    const std::size_t end_bytes = static_cast<std::size_t>(offset_bytes) + out.size();
    const std::size_t aligned_end =
        std::min(static_cast<std::size_t>(*file_size), math::align_up(end_bytes, align));
    const std::size_t total_aligned = aligned_end - aligned_start;
    const std::size_t buf_bytes =
        math::align_up(std::min(total_aligned, k_direct_io_chunk_bytes), align);

    HostBuffer buf{static_cast<std::byte*>(os::alloc_host(buf_bytes)), buf_bytes};
    if (buf.ptr == nullptr) return false;

    std::size_t file_pos = aligned_start;
    std::size_t out_pos = 0;
    while (out_pos < out.size()) {
        const std::size_t remaining_file_bytes = static_cast<std::size_t>(*file_size) - file_pos;
        const std::size_t read_bytes = std::min(buf_bytes, remaining_file_bytes);
        const std::size_t aligned_read_bytes =
            (read_bytes < align || (read_bytes % align) != 0) ? math::align_up(read_bytes, align)
                                                              : read_bytes;
        const std::size_t got =
            os::pread_direct(file.handle, file_pos, std::min(aligned_read_bytes, buf_bytes),
                             buf.ptr);
        const std::size_t skip =
            file_pos < offset_bytes ? static_cast<std::size_t>(offset_bytes - file_pos) : 0u;
        const std::size_t avail = got > skip ? (got - skip) : 0u;
        const std::size_t copy_n = std::min(avail, out.size() - out_pos);
        if (copy_n == 0) return false;
        std::memcpy(out.data() + out_pos, buf.ptr + skip, copy_n);
        out_pos += copy_n;
        file_pos += read_bytes;
    }
    return true;
}

bool read_payload(const std::filesystem::path& path, uint64_t offset_bytes,
                  std::span<std::byte> out) {
    if (out.empty()) return true;
    if (out.size() >= k_direct_io_min_bytes) {
        try {
            if (read_payload_direct(path, offset_bytes, out)) return true;
        } catch (const std::exception&) {
        }
    }
    try {
        OwnedFile file{os::open_readonly(path)};
        os::pread_all(file.handle, offset_bytes, out.size(), out.data());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

class DiskStore final : public Store {
  public:
    DiskStore(std::filesystem::path dir, std::size_t budget_bytes, Fingerprint fingerprint)
        : dir_(std::move(dir)),
          budget_bytes_(budget_bytes),
          fingerprint_(fingerprint) {
        if (dir_.empty()) {
            throw std::invalid_argument("tier::disk::open: directory path must not be empty");
        }
        try {
            os::create_dir_private(dir_);
        } catch (const std::exception& e) {
            throw std::runtime_error("tier::disk::open: failed to create directory " +
                                     os::path_utf8(dir_) + ": " + e.what());
        }
        scan_existing();
    }

    ~DiskStore() noexcept override {
        try {
            std::lock_guard lock(mu_);
            if (!tombstones_.empty()) {
                const auto dir_lock = os::DirLock::lock_exclusive(dir_);
                sweep_tombstones_locked();
            }
        } catch (...) {
        }
    }

    Kind kind() const noexcept override { return Kind::disk; }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        return find_longest_prefix(slots_, prompt, min_tokens, Location::disk, true, tenant_ns,
                                   images);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            if (s.id == id && s.state == BlockState::resident_l3) return s.meta;
        }
        return nullptr;
    }

    std::optional<uint64_t> park(Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        throw std::runtime_error("tier::disk::park: CUDA device transfer requires CUDA tier wrapper");
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::restore: CUDA device transfer requires CUDA tier wrapper");
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        return park_chunks(std::move(entry), std::span<const std::span<const std::byte>>(&blob, 1),
                           protected_id);
    }

    std::optional<uint64_t> park_chunked(Entry entry, std::size_t total_bytes,
                                         const ChunkWriter& write_chunk, Stream stream,
                                         uint64_t protected_id = 0) override {
        return park_streamed(
            std::move(entry), total_bytes, std::nullopt,
            [&](std::size_t payload_off, std::byte* dst, std::size_t len) -> bool {
                return write_chunk(payload_off, len, dst, false, stream);
            },
            protected_id);
    }

    std::optional<uint64_t> park_chunks(Entry entry,
                                        std::span<const std::span<const std::byte>> chunks,
                                        uint64_t protected_id = 0) override {
        std::size_t payload_bytes = 0;
        math::Checksum64 checksum{};
        for (const std::span<const std::byte> chunk : chunks) {
            if (chunk.size() > std::numeric_limits<std::size_t>::max() - payload_bytes) {
                return std::nullopt;
            }
            payload_bytes += chunk.size();
            if (!chunk.empty()) checksum.update(chunk.data(), chunk.size());
        }
        const uint64_t payload_cs = checksum.finish();
        return park_streamed(
            std::move(entry), payload_bytes, payload_cs,
            [chunks](std::size_t payload_off, std::byte* dst, std::size_t len) -> bool {
                std::size_t cursor = 0;
                std::size_t copied = 0;
                for (const std::span<const std::byte> chunk : chunks) {
                    const std::size_t c_end = cursor + chunk.size();
                    if (c_end > payload_off + copied && copied < len) {
                        const std::size_t local_off = (payload_off + copied) - cursor;
                        const std::size_t copy_n =
                            std::min(len - copied, chunk.size() - local_off);
                        std::memcpy(dst + copied, chunk.data() + local_off, copy_n);
                        copied += copy_n;
                        if (copied == len) return true;
                    }
                    cursor = c_end;
                }
                return copied == len;
            },
            protected_id);
    }

    template <class FillPayloadFn>
    std::optional<uint64_t> park_streamed(Entry entry, std::size_t payload_bytes,
                                          std::optional<uint64_t> known_checksum,
                                          FillPayloadFn&& fill_payload, uint64_t protected_id) {
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        sweep_tombstones_locked();
        if (payload_bytes > budget_bytes_) return std::nullopt;
        const std::size_t remaining_bytes = budget_bytes_ - payload_bytes;

        const std::filesystem::path target =
            entry_path(entry.tokens, entry.tenant_ns, entry.image_digests, entry.warmed_prefix);
        {
            std::error_code target_ec;
            if (std::filesystem::is_directory(target, target_ec)) return std::nullopt;
        }
        std::size_t pinned_bytes = 0;
        for (const Slot& slot : slots_) {
            const bool is_prot = (protected_id != 0 && slot.id == protected_id);
            const bool is_warm = !entry.warmed_prefix && slot.state == BlockState::resident_l3 &&
                                 slot.meta->entry.warmed_prefix;
            const bool same_key = slot.meta->entry.tenant_ns == entry.tenant_ns &&
                                  slot.meta->entry.image_digests == entry.image_digests &&
                                  slot.meta->entry.tokens == entry.tokens;
            if (is_prot) {
                if (same_key && (!entry.warmed_prefix || slot.meta->entry.warmed_prefix)) {
                    return slot.id;
                }
                if (slot.file_path == target) return std::nullopt;
                pinned_bytes += slot.meta->payload_bytes;
            } else if (is_warm) {
                if (same_key) return slot.id;
                pinned_bytes += slot.meta->payload_bytes;
            }
        }
        const std::vector<PeerFile> peer_files = collect_peer_files_locked(target);
        if (pinned_bytes > remaining_bytes) return std::nullopt;

        const auto plan =
            plan_admission_locked(entry, target, remaining_bytes, protected_id, peer_files);
        if (!plan.has_value()) return std::nullopt;

        const uint64_t tick = ++clock_;
        FileHeader header{};
        header.fingerprint = fingerprint_;
        header.token_count = static_cast<uint64_t>(entry.tokens.size());
        header.drafter_context_count = static_cast<uint64_t>(entry.drafter_context.size());
        header.runtime_metadata_count = static_cast<uint64_t>(entry.runtime_metadata.size());
        header.image_digest_count = static_cast<uint64_t>(entry.image_digests.size());
        header.payload_bytes = static_cast<uint64_t>(payload_bytes);
        header.last_used_tick = tick;
        header.tenant_ns = entry.tenant_ns;
        header.payload_checksum = known_checksum.value_or(0);

        const uint64_t payload_offset =
            k_header_bytes + entry.tokens.size() * sizeof(int32_t) +
            entry.drafter_context.size() * sizeof(int32_t) +
            entry.runtime_metadata.size() * sizeof(int32_t) +
            entry.image_digests.size() * k_image_digest_bytes;
        const uint64_t id = next_id_;
        auto entry_meta =
            std::make_shared<const Meta>(Meta{id, std::move(entry), payload_bytes, Location::disk});
        Slot next{id, target, payload_offset, 0, tick, std::move(entry_meta),
                  BlockState::resident_l3, 0};

        DiskWrite writer(target, direct_io_supported_);
        const WriteStatus write_status =
            writer.stage(header, next.meta->entry, payload_bytes, fill_payload,
                         !known_checksum.has_value());
        if (write_status != WriteStatus::ok) {
            writer.discard();
            sweep_orphan_temps_locked();
            return std::nullopt;
        }
        next.payload_checksum = header.payload_checksum;
        const std::size_t unfreed_peer_bytes = commit_victims_locked(*plan);

        std::size_t replaced_live_bytes = 0;
        for (const Slot& s : slots_) {
            if (s.file_path == target) replaced_live_bytes += s.meta->payload_bytes;
        }
        std::size_t replaced_tombstone_bytes = 0;
        for (const Tombstone& t : tombstones_) {
            if (t.accounted && t.file_path == target) {
                replaced_tombstone_bytes += t.payload_bytes;
            }
        }
        const std::size_t kept_live = live_used_bytes_ - replaced_live_bytes;
        const std::size_t kept_tomb = tombstone_bytes_ - replaced_tombstone_bytes;
        if (kept_live + kept_tomb + unfreed_peer_bytes + payload_bytes > budget_bytes_) {
            writer.discard();
            sweep_orphan_temps_locked();
            return std::nullopt;
        }

        if (!writer.commit()) {
            sweep_orphan_temps_locked();
            return std::nullopt;
        }

        for (std::size_t i = tombstones_.size(); i > 0; --i) {
            Tombstone& t = tombstones_[i - 1];
            if (t.file_path != target) continue;
            if (t.accounted) {
                tombstone_bytes_ -= t.payload_bytes;
                t.accounted = false;
            }
            t.file_path.clear();
            if (t.in_flight_reads == 0) {
                tombstones_.erase(tombstones_.begin() + static_cast<std::ptrdiff_t>(i - 1));
            }
        }

        const auto replaced = std::find_if(slots_.begin(), slots_.end(), [&](const Slot& s) {
            return s.file_path == target;
        });
        std::size_t old_bytes = 0;
        if (replaced == slots_.end()) {
            slots_.push_back(std::move(next));
        } else {
            old_bytes = replaced->meta->payload_bytes;
            push_evicted_id_locked(replaced->id);
            *replaced = std::move(next);
        }
        live_used_bytes_ = live_used_bytes_ - old_bytes + payload_bytes;
        ++next_id_;
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        const auto it = std::find_if(slots_.begin(), slots_.end(),
                                     [id](const Slot& s) { return s.id == id; });
        if (it == slots_.end() || it->state != BlockState::resident_l3) return false;
        if (out_blob.size() != it->meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::disk::restore_bytes: out_blob size mismatch payload_bytes");
        }

        const auto read_and_verify = [&]() -> bool {
            return (out_blob.empty() ||
                    read_payload(it->file_path, it->payload_offset_bytes, out_blob)) &&
                   math::checksum64(out_blob.data(), out_blob.size()) == it->payload_checksum;
        };

        if (!read_and_verify()) {
            const auto dir_lock = os::DirLock::lock_exclusive(dir_);
            const std::size_t idx = static_cast<std::size_t>(it - slots_.begin());
            std::optional<LoadedEntry> re_entry;
            const ProbeStatus re_status = probe_full_entry(it->file_path, re_entry);
            if (re_status == ProbeStatus::ok && re_entry.has_value()) {
                it->payload_offset_bytes = re_entry->payload_offset_bytes;
                it->payload_checksum = re_entry->payload_checksum;
                it->last_used_tick = ++clock_;
                const std::size_t old_bytes = it->meta->payload_bytes;
                const std::size_t new_bytes = re_entry->payload_bytes;
                it->meta = std::make_shared<const Meta>(
                    Meta{it->id, std::move(re_entry->entry), new_bytes, Location::disk});
                live_used_bytes_ = live_used_bytes_ - old_bytes + new_bytes;
                if (new_bytes == out_blob.size()) {
                    if (read_and_verify()) {
                        std::error_code ec;
                        std::filesystem::last_write_time(
                            it->file_path, std::filesystem::file_time_type::clock::now(), ec);
                        return true;
                    }
                    perf::state().note("tier_checksum_corrupt",
                                       "disk KV restore checksum mismatch; entry poisoned");
                    (void)erase_at_locked(idx);
                }
                return false;
            }
            if (re_status == ProbeStatus::corrupt || re_status == ProbeStatus::unreadable) {
                perf::state().note("tier_checksum_corrupt",
                                   "disk KV restore detected corrupt entry; poisoned");
                (void)erase_at_locked(idx);
                return false;
            }
            push_evicted_id_locked(it->id);
            live_used_bytes_ -= it->meta->payload_bytes;
            slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(idx));
            return false;
        }

        it->last_used_tick = ++clock_;
        std::error_code ec;
        std::filesystem::last_write_time(
            it->file_path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    bool restore_chunked(uint64_t id, std::size_t total_bytes, const ChunkReader& read_chunk,
                         Stream stream, CancelToken cancel = {},
                         bool requires_host_visible_sync = false) override {
        (void)requires_host_visible_sync;
        if (cancel.is_requested()) return false;

        std::shared_ptr<const Meta> source;
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t expected_checksum = 0;
        {
            std::lock_guard lock(mu_);
            const auto it = std::find_if(slots_.begin(), slots_.end(),
                                         [id](const Slot& s) { return s.id == id; });
            if (it == slots_.end() || it->state != BlockState::resident_l3) return false;
            if (total_bytes != it->meta->payload_bytes) {
                throw std::invalid_argument(
                    "tier::disk::restore_chunked: total_bytes mismatch payload_bytes");
            }
            ++it->in_flight_reads;
            source = it->meta;
            file_path = it->file_path;
            payload_offset_bytes = it->payload_offset_bytes;
            expected_checksum = it->payload_checksum;
        }

        struct ReadPin {
            DiskStore& store;
            uint64_t slot_id = 0;
            bool released = false;
            void unlock_locked() noexcept {
                if (released) return;
                released = true;
                store.end_read_locked(slot_id);
            }
            ~ReadPin() noexcept {
                if (!released) {
                    std::lock_guard lock(store.mu_);
                    store.end_read_locked(slot_id);
                }
            }
        } read_pin{*this, id, false};

        math::Checksum64 checksum{};
        bool io_failed = false;
        bool checksum_failed = false;
        bool consumer_aborted = false;
        if (total_bytes > 0) {
            OwnedFile file{};
            try {
                file.handle = os::open_readonly(file_path);
            } catch (const std::exception&) {
                io_failed = true;
            }
            if (!io_failed) {
                const std::size_t dynamic_stage_bytes = detail::pick_host_stage_bytes(
                    total_bytes, os::host_mem_info().effective_available_bytes());
                const std::size_t chunk_cap =
                    dynamic_stage_bytes > 0 ? dynamic_stage_bytes
                                            : std::min(total_bytes, k_restore_chunk_bytes);
                if (total_bytes <= chunk_cap) {
                    std::vector<std::byte> full_buf(total_bytes);
                    try {
                        os::pread_all(file.handle, payload_offset_bytes, total_bytes,
                                      full_buf.data());
                    } catch (const std::exception&) {
                        io_failed = true;
                    }
                    if (!io_failed) {
                        checksum.update(full_buf.data(), total_bytes);
                        if (checksum.finish() != expected_checksum) {
                            checksum_failed = true;
                        } else if (!cancel.is_requested()) {
                            if (!read_chunk(0, total_bytes, full_buf.data(), false, stream)) {
                                consumer_aborted = true;
                            }
                        }
                    }
                } else {
                    std::vector<std::byte> chunk_buf(chunk_cap);
                    math::Checksum64 verify_checksum{};
                    for (std::size_t offset = 0; offset < total_bytes;) {
                        if (cancel.is_requested()) return false;
                        const std::size_t take = std::min(chunk_cap, total_bytes - offset);
                        try {
                            os::pread_all(file.handle, payload_offset_bytes + offset, take,
                                          chunk_buf.data());
                        } catch (const std::exception&) {
                            io_failed = true;
                            break;
                        }
                        verify_checksum.update(chunk_buf.data(), take);
                        offset += take;
                    }
                    if (!io_failed) {
                        if (verify_checksum.finish() != expected_checksum) {
                            checksum_failed = true;
                        } else {
                            for (std::size_t offset = 0; offset < total_bytes;) {
                                if (cancel.is_requested()) return false;
                                const std::size_t take = std::min(chunk_cap, total_bytes - offset);
                                try {
                                    os::pread_all(file.handle, payload_offset_bytes + offset, take,
                                                  chunk_buf.data());
                                } catch (const std::exception&) {
                                    io_failed = true;
                                    break;
                                }
                                checksum.update(chunk_buf.data(), take);
                                if (cancel.is_requested()) return false;
                                if (!read_chunk(offset, take, chunk_buf.data(), false, stream)) {
                                    consumer_aborted = true;
                                    break;
                                }
                                offset += take;
                            }
                            if (!io_failed && !consumer_aborted &&
                                checksum.finish() != expected_checksum) {
                                checksum_failed = true;
                            }
                        }
                    }
                }
            }
        }
        if (cancel.is_requested() || consumer_aborted) return false;

        std::lock_guard lock(mu_);
        const auto it = std::find_if(slots_.begin(), slots_.end(),
                                     [id](const Slot& s) { return s.id == id; });
        if (it == slots_.end()) {
            const bool in_tombstones = std::any_of(
                tombstones_.begin(), tombstones_.end(),
                [id](const Tombstone& t) noexcept { return t.id == id; });
            read_pin.unlock_locked();
            if (!in_tombstones) return false;
            return !io_failed && !checksum_failed && !cancel.is_requested() &&
                   (total_bytes == 0 || checksum.finish() == expected_checksum);
        }
        if (it->meta != source) {
            read_pin.unlock_locked();
            return false;
        }
        read_pin.unlock_locked();
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        if (checksum_failed) {
            perf::state().note("tier_checksum_corrupt",
                               "disk KV chunked restore checksum mismatch; entry poisoned");
            (void)erase_at_locked(static_cast<std::size_t>(it - slots_.begin()));
            return false;
        }
        std::optional<LoadedEntry> current_entry;
        const ProbeStatus current_status = probe_full_entry(file_path, current_entry);
        if (cancel.is_requested() || current_status == ProbeStatus::unreadable) return false;
        const std::size_t remaining = live_used_bytes_ - source->payload_bytes;
        if (!current_entry || remaining + tombstone_bytes_ > budget_bytes_ ||
            current_entry->payload_bytes > budget_bytes_ - (remaining + tombstone_bytes_)) {
            push_evicted_id_locked(id);
            live_used_bytes_ = remaining;
            slots_.erase(it);
            return false;
        }
        auto& file = *current_entry;
        if (file.payload_checksum != expected_checksum || file.payload_bytes != total_bytes ||
            file.payload_offset_bytes != payload_offset_bytes || !same_entry(source->entry, file.entry)) {
            it->meta = std::make_shared<const Meta>(
                Meta{id, std::move(file.entry), file.payload_bytes, Location::disk});
            it->payload_offset_bytes = file.payload_offset_bytes;
            it->payload_checksum = file.payload_checksum;
            live_used_bytes_ = remaining + file.payload_bytes;
            return false;
        }
        if (io_failed) {
            perf::state().note("tier_disk_io_error", "disk KV chunked restore I/O error");
            return false;
        }
        if (checksum.finish() != expected_checksum) {
            perf::state().note("tier_checksum_corrupt",
                               "disk KV chunked restore checksum mismatch; entry poisoned");
            (void)erase_at_locked(static_cast<std::size_t>(it - slots_.begin()));
            return false;
        }
        it->last_used_tick = ++clock_;
        std::error_code ec;
        std::filesystem::last_write_time(file_path, std::filesystem::file_time_type::clock::now(), ec);
        return !cancel.is_requested();
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        sweep_tombstones_locked();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id == id) {
                (void)erase_at_locked(i);
                return;
            }
        }
    }

    void clear(TierMask mask = TierMask::all) override {
        if (!has_tier(mask, TierMask::l3_disk)) return;
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        sweep_tombstones_locked();
        for (std::size_t i = slots_.size(); i > 0; --i) {
            (void)erase_at_locked(i - 1);
        }
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        int live_slots = 0;
        for (const Slot& s : slots_) {
            if (s.state == BlockState::resident_l3) ++live_slots;
        }
        Stats s{};
        s.disk = Usage{live_slots, live_used_bytes_ + tombstone_bytes_, budget_bytes_};
        return s;
    }

    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<const Slot*> ordered;
        ordered.reserve(slots_.size());
        for (const Slot& s : slots_) {
            if (s.state == BlockState::resident_l3 && s.meta) ordered.push_back(&s);
        }
        std::sort(ordered.begin(), ordered.end(), [](const Slot* a, const Slot* b) noexcept {
            return a->last_used_tick > b->last_used_tick;
        });
        std::vector<std::shared_ptr<const Meta>> out;
        out.reserve(ordered.size());
        for (const Slot* s : ordered) out.push_back(s->meta);
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        std::size_t live = 0;
        for (const Slot& s : slots_) {
            if (s.state == BlockState::resident_l3) ++live;
        }
        return live;
    }

    void drain_evicted_ids(std::vector<uint64_t>& out) override {
        std::lock_guard lock(mu_);
        if (evicted_ids_.empty()) return;
        out.insert(out.end(), evicted_ids_.begin(), evicted_ids_.end());
        evicted_ids_.clear();
    }

  private:
    struct Slot {
        uint64_t id = 0;
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t payload_checksum = 0;
        uint64_t last_used_tick = 0;
        std::shared_ptr<const Meta> meta;
        BlockState state = BlockState::resident_l3;
        uint32_t in_flight_reads = 0;
    };

    struct Tombstone {
        uint64_t id = 0;
        std::filesystem::path file_path;
        std::size_t payload_bytes = 0;
        uint32_t in_flight_reads = 0;
        bool accounted = true;
    };

    struct LoadedEntry {
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t payload_checksum = 0;
        std::size_t payload_bytes = 0;
        uint64_t header_tick = 0;
        int64_t mtime_ticks = 0;
        Entry entry;
    };

    struct PeerFile {
        std::filesystem::path file_path;
        std::size_t payload_bytes = 0;
        int64_t mtime_ticks = 0;
        bool warmed_prefix = false;
    };

    struct AdmissionPlan {
        std::vector<uint64_t> victim_ids;
        std::vector<std::pair<std::filesystem::path, std::size_t>> peer_victims;
        std::size_t replaced_live_bytes = 0;
        std::size_t replaced_tombstone_bytes = 0;
        bool evicted_lru = false;
    };

    std::filesystem::path entry_path(std::span<const int32_t> tokens, uint64_t tenant_ns,
                                     std::span<const ImageDigest> images,
                                     bool warmed_prefix) const {
        const char* suffix = warmed_prefix ? k_warm_prefix_suffix : ".kv";
        return dir_ / (os::hex_u64(fingerprint_digest(fingerprint_)) + "_" +
                       os::hex_u64(hash_entry_key(tokens, tenant_ns, images)) + suffix);
    }

    static void sort_peer_files(std::vector<PeerFile>& files) noexcept {
        std::sort(files.begin(), files.end(), [](const PeerFile& a, const PeerFile& b) noexcept {
            if (a.warmed_prefix != b.warmed_prefix) return !a.warmed_prefix;
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
            return a.file_path < b.file_path;
        });
    }

    bool should_evict_peer_locked(std::size_t best_own, const PeerFile& peer) const {
        if (best_own >= slots_.size()) return true;
        const bool own_warmed =
            slots_[best_own].state == BlockState::resident_l3 &&
            slots_[best_own].meta->entry.warmed_prefix;
        if (peer.warmed_prefix != own_warmed) return !peer.warmed_prefix;
        std::error_code mtime_ec;
        const auto own_mtime =
            std::filesystem::last_write_time(slots_[best_own].file_path, mtime_ec);
        const int64_t own_ticks =
            mtime_ec ? 0 : static_cast<int64_t>(own_mtime.time_since_epoch().count());
        return peer.mtime_ticks <= own_ticks;
    }

    std::vector<PeerFile> collect_peer_files_locked(
        const std::filesystem::path& exclude_path = {}) const {
        std::vector<PeerFile> out;
        std::error_code ec;
        for (const auto& dir_ent : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            const auto st = dir_ent.symlink_status(ec);
            if (ec || !std::filesystem::is_regular_file(st)) continue;
            const std::filesystem::path p = dir_ent.path();
            if (p == exclude_path || p.extension() != ".kv") continue;
            const std::string name = os::path_utf8(p.filename());
            if (name.find(".kv.tmp.") != std::string::npos) continue;
            const bool owned =
                std::any_of(slots_.begin(), slots_.end(),
                            [&](const Slot& s) { return s.file_path == p; }) ||
                std::any_of(tombstones_.begin(), tombstones_.end(),
                            [&](const Tombstone& t) { return t.file_path == p; });
            if (owned) continue;
            const HeaderProbe probe = probe_header(p);
            if (probe.status == ProbeStatus::foreign || probe.status == ProbeStatus::ok) {
                out.push_back(PeerFile{p, probe.payload_bytes, probe.mtime_ticks,
                                       probe.warmed_prefix});
            }
        }
        sort_peer_files(out);
        return out;
    }

    std::optional<AdmissionPlan> plan_admission_locked(
        const Entry& entry, const std::filesystem::path& target, std::size_t remaining_bytes,
        uint64_t protected_id, std::span<const PeerFile> peer_files) const {
        AdmissionPlan plan{};
        std::vector<bool> planned(slots_.size(), false);
        std::size_t freed_bytes = 0;
        std::size_t peer_bytes = 0;
        for (const PeerFile& pf : peer_files) peer_bytes += pf.payload_bytes;
        std::size_t peer_cursor = 0;
        std::error_code ec;
        auto mark = [&](std::size_t idx) {
            if (std::filesystem::is_directory(slots_[idx].file_path, ec)) return false;
            planned[idx] = true;
            plan.victim_ids.push_back(slots_[idx].id);
            freed_bytes += slots_[idx].meta->payload_bytes;
            return true;
        };
        for (const Tombstone& t : tombstones_) {
            if (t.accounted && t.file_path == target) {
                plan.replaced_tombstone_bytes += t.payload_bytes;
            }
        }
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id == protected_id) continue;
            if (slots_[i].file_path == target) {
                plan.replaced_live_bytes += slots_[i].meta->payload_bytes;
            } else if (slots_[i].state == BlockState::resident_l3 &&
                       !slots_[i].meta->entry.warmed_prefix &&
                       is_superseded_by(slots_[i].meta->entry, entry) && !mark(i)) {
                return std::nullopt;
            }
        }
        auto total_live_bytes = [&]() noexcept -> std::size_t {
            return (live_used_bytes_ - plan.replaced_live_bytes) +
                   (tombstone_bytes_ - plan.replaced_tombstone_bytes) + peer_bytes - freed_bytes;
        };
        while (total_live_bytes() > remaining_bytes) {
            const std::size_t best_own =
                pick_lru_victim_locked(entry.warmed_prefix, target, protected_id, &planned);
            const bool has_peer = peer_cursor < peer_files.size();
            const bool has_own = (best_own < slots_.size());
            if (!has_own && !has_peer) return std::nullopt;
            if (has_peer && should_evict_peer_locked(best_own, peer_files[peer_cursor])) {
                const PeerFile& pf = peer_files[peer_cursor++];
                plan.peer_victims.emplace_back(pf.file_path, pf.payload_bytes);
                freed_bytes += pf.payload_bytes;
            } else if (!mark(best_own)) {
                return std::nullopt;
            }
            plan.evicted_lru = true;
        }
        return plan;
    }

    std::size_t commit_victims_locked(const AdmissionPlan& plan) {
        for (uint64_t victim_id : plan.victim_ids) {
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].id == victim_id) {
                    (void)erase_at_locked(i);
                    break;
                }
            }
        }
        std::size_t unfreed_peer_bytes = 0;
        std::error_code ec;
        for (const auto& [p, bytes] : plan.peer_victims) {
            if (fault::should_fail(fault::Point::disk_eacces_unlink)) {
                unfreed_peer_bytes += bytes;
                continue;
            }
            ec.clear();
            std::filesystem::remove(p, ec);
            if (ec) unfreed_peer_bytes += bytes;
        }
        if (plan.evicted_lru) {
            perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation",
                               perf::NoteSeverity::info);
        }
        return unfreed_peer_bytes;
    }

    std::size_t pick_lru_victim_locked(bool allow_warmed_prefix,
                                       const std::filesystem::path& protected_path,
                                       uint64_t protected_id,
                                       const std::vector<bool>* skip = nullptr) const noexcept {
        auto prio = [](const Slot& s) {
            return std::pair{s.meta->entry.warmed_prefix, s.last_used_tick};
        };
        std::size_t best = slots_.size();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.state != BlockState::resident_l3 || (skip && (*skip)[i]) ||
                s.id == protected_id ||
                s.file_path == protected_path || (!allow_warmed_prefix && prio(s).first)) {
                continue;
            }
            if (best == slots_.size() || prio(s) < prio(slots_[best])) best = i;
        }
        return best;
    }

    void push_evicted_id_locked(uint64_t id) {
        if (evicted_ids_.size() >= k_max_pending_evicted_ids) {
            evicted_ids_.erase(
                evicted_ids_.begin(),
                evicted_ids_.begin() + static_cast<std::ptrdiff_t>(evicted_ids_.size() / 2));
        }
        evicted_ids_.push_back(id);
    }

    void sweep_tombstones_locked() noexcept {
        std::error_code ec;
        for (std::size_t i = tombstones_.size(); i > 0; --i) {
            const std::size_t idx = i - 1;
            Tombstone& t = tombstones_[idx];
            if (t.in_flight_reads > 0) continue;
            if (t.file_path.empty()) {
                if (t.accounted) tombstone_bytes_ -= t.payload_bytes;
                tombstones_.erase(tombstones_.begin() + static_cast<std::ptrdiff_t>(idx));
                continue;
            }
            if (fault::should_fail(fault::Point::disk_eacces_unlink)) continue;
            ec.clear();
            const bool removed = std::filesystem::remove(t.file_path, ec);
            if (!ec) {
                (void)removed;
                if (t.accounted) tombstone_bytes_ -= t.payload_bytes;
                tombstones_.erase(tombstones_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
    }

    void end_read_locked(uint64_t slot_id) noexcept {
        for (Slot& s : slots_) {
            if (s.id == slot_id) {
                if (s.in_flight_reads > 0) --s.in_flight_reads;
                return;
            }
        }
        for (std::size_t i = 0; i < tombstones_.size(); ++i) {
            Tombstone& t = tombstones_[i];
            if (t.id != slot_id) continue;
            if (t.in_flight_reads > 0) --t.in_flight_reads;
            if (t.in_flight_reads == 0 && t.file_path.empty()) {
                if (t.accounted) tombstone_bytes_ -= t.payload_bytes;
                tombstones_.erase(tombstones_.begin() + static_cast<std::ptrdiff_t>(i));
            }
            return;
        }
    }

    bool erase_at_locked(std::size_t idx) {
        Slot slot = std::move(slots_[idx]);
        slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(idx));
        const std::size_t payload_bytes = slot.meta ? slot.meta->payload_bytes : 0;
        live_used_bytes_ -= payload_bytes;
        push_evicted_id_locked(slot.id);

        if (slot.in_flight_reads > 0) {
            tombstone_bytes_ += payload_bytes;
            tombstones_.push_back(Tombstone{slot.id, std::move(slot.file_path), payload_bytes,
                                            slot.in_flight_reads, true});
            return true;
        }
        bool unlink_failed = fault::should_fail(fault::Point::disk_eacces_unlink);
        if (!unlink_failed) {
            std::error_code ec;
            std::filesystem::remove(slot.file_path, ec);
            unlink_failed = static_cast<bool>(ec);
        }
        if (unlink_failed) {
            tombstone_bytes_ += payload_bytes;
            tombstones_.push_back(Tombstone{slot.id, std::move(slot.file_path), payload_bytes, 0,
                                            true});
            perf::state().note("tier_tombstone_quarantined",
                               "disk KV victim unlink failed; quarantined as tombstone");
            return false;
        }
        return true;
    }

    void sweep_orphan_temps_locked() {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            const auto st = entry.symlink_status(ec);
            if (ec || !std::filesystem::is_regular_file(st)) continue;
            const std::filesystem::path p = entry.path();
            if (os::path_utf8(p.filename()).find(".kv.tmp.") != std::string::npos) {
                std::filesystem::remove(p, ec);
                ec.clear();
            }
        }
    }

    bool evict_lru_locked(bool allow_warmed_prefix,
                          const std::filesystem::path& protected_path = {},
                          uint64_t protected_id = 0) {
        const std::size_t best =
            pick_lru_victim_locked(allow_warmed_prefix, protected_path, protected_id);
        if (best == slots_.size()) return false;
        if (!erase_at_locked(best)) return false;
        perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation",
                           perf::NoteSeverity::info);
        return true;
    }

    enum class ProbeStatus : uint8_t { ok, foreign, corrupt, unreadable, unrelated };

    struct HeaderProbe {
        ProbeStatus status = ProbeStatus::unreadable;
        std::filesystem::path file_path;
        std::array<std::byte, k_header_bytes> raw_header{};
        FileHeader header{};
        uint64_t payload_offset_bytes = 0;
        std::size_t payload_bytes = 0;
        int64_t mtime_ticks = 0;
        bool warmed_prefix = false;
    };

    HeaderProbe probe_header(const std::filesystem::path& p) const {
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(p, ec);
        if (ec) return HeaderProbe{ProbeStatus::unreadable};
        const std::string filename = os::path_utf8(p.filename());
        const bool seppia_name = has_seppia_kv_filename(filename);
        if (file_bytes < k_header_bytes) {
            if (seppia_name) return HeaderProbe{ProbeStatus::corrupt};
            if (file_bytes >= k_magic.size()) {
                try {
                    OwnedFile file{os::open_readonly(p)};
                    std::array<std::byte, 4> head{};
                    os::pread_all(file.handle, 0, head.size(), head.data());
                    if (std::memcmp(head.data(), k_magic.data(), 4) == 0) {
                        return HeaderProbe{ProbeStatus::corrupt};
                    }
                } catch (const std::exception&) {
                    return HeaderProbe{ProbeStatus::unreadable};
                }
            }
            return HeaderProbe{ProbeStatus::unrelated};
        }

        try {
            OwnedFile file{os::open_readonly(p)};
            std::array<std::byte, k_header_bytes> raw_header{};
            os::pread_all(file.handle, 0, raw_header.size(), raw_header.data());

            const bool has_magic = std::memcmp(raw_header.data(), k_magic.data(), 4) == 0;
            if (!has_magic && !seppia_name) return HeaderProbe{ProbeStatus::unrelated};

            const auto header = decode_header(raw_header);
            if (!header.has_value()) return HeaderProbe{ProbeStatus::corrupt};
            if (header->token_count > k_max_tokens ||
                header->drafter_context_count > k_max_drafter_context_tokens ||
                header->runtime_metadata_count > k_max_runtime_metadata ||
                header->image_digest_count > k_max_image_digests) {
                return HeaderProbe{ProbeStatus::corrupt};
            }

            const uint64_t tokens_bytes = header->token_count * sizeof(int32_t);
            const uint64_t draft_bytes = header->drafter_context_count * sizeof(int32_t);
            const uint64_t runtime_bytes = header->runtime_metadata_count * sizeof(int32_t);
            const uint64_t image_bytes = header->image_digest_count * k_image_digest_bytes;
            const uint64_t payload_offset =
                k_header_bytes + tokens_bytes + draft_bytes + runtime_bytes + image_bytes;
            if (payload_offset > file_bytes ||
                header->payload_bytes != file_bytes - payload_offset) {
                return HeaderProbe{ProbeStatus::corrupt};
            }

            const auto mtime = std::filesystem::last_write_time(p, ec);
            const int64_t mtime_ticks =
                ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());
            const bool warmed = filename.ends_with(k_warm_prefix_suffix);

            if (header->fingerprint != fingerprint_) {
                const std::string expected_prefix =
                    os::hex_u64(fingerprint_digest(header->fingerprint)) + "_";
                if (!seppia_name || !filename.starts_with(expected_prefix)) {
                    return HeaderProbe{ProbeStatus::corrupt};
                }
                return HeaderProbe{ProbeStatus::foreign,
                                   p,
                                   {},
                                   {},
                                   payload_offset,
                                   static_cast<std::size_t>(header->payload_bytes),
                                   mtime_ticks,
                                   warmed};
            }

            return HeaderProbe{ProbeStatus::ok,
                               p,
                               raw_header,
                               *header,
                               payload_offset,
                               static_cast<std::size_t>(header->payload_bytes),
                               mtime_ticks,
                               warmed};
        } catch (const std::exception&) {
            return HeaderProbe{ProbeStatus::unreadable};
        }
    }

    ProbeStatus load_entry_meta(const HeaderProbe& hp, std::optional<LoadedEntry>& out) const {
        out.reset();
        try {
            OwnedFile file{os::open_readonly(hp.file_path)};
            const uint64_t meta_bytes = hp.payload_offset_bytes - k_header_bytes;
            std::vector<std::byte> meta_buf(static_cast<std::size_t>(meta_bytes));
            if (meta_bytes > 0) {
                os::pread_all(file.handle, k_header_bytes, meta_buf.size(), meta_buf.data());
            }
            if (hash_meta_checksum(hp.raw_header.data(), meta_buf) != hp.header.meta_checksum) {
                return ProbeStatus::corrupt;
            }

            const uint64_t tokens_bytes = hp.header.token_count * sizeof(int32_t);
            const uint64_t draft_bytes = hp.header.drafter_context_count * sizeof(int32_t);
            const uint64_t runtime_bytes = hp.header.runtime_metadata_count * sizeof(int32_t);

            Entry entry{};
            entry.warmed_prefix = hp.warmed_prefix;
            entry.tenant_ns = hp.header.tenant_ns;
            std::size_t offset = 0;
            entry.tokens.resize(static_cast<std::size_t>(hp.header.token_count));
            if (tokens_bytes > 0) {
                std::memcpy(entry.tokens.data(), meta_buf.data() + offset,
                            static_cast<std::size_t>(tokens_bytes));
                offset += static_cast<std::size_t>(tokens_bytes);
            }
            entry.drafter_context.resize(
                static_cast<std::size_t>(hp.header.drafter_context_count));
            if (draft_bytes > 0) {
                std::memcpy(entry.drafter_context.data(), meta_buf.data() + offset,
                            static_cast<std::size_t>(draft_bytes));
                offset += static_cast<std::size_t>(draft_bytes);
            }
            entry.runtime_metadata.resize(
                static_cast<std::size_t>(hp.header.runtime_metadata_count));
            if (runtime_bytes > 0) {
                std::memcpy(entry.runtime_metadata.data(), meta_buf.data() + offset,
                            static_cast<std::size_t>(runtime_bytes));
                offset += static_cast<std::size_t>(runtime_bytes);
            }
            entry.image_digests.resize(static_cast<std::size_t>(hp.header.image_digest_count));
            for (uint64_t i = 0; i < hp.header.image_digest_count; ++i) {
                std::span<const std::byte, k_image_digest_bytes> raw_img(
                    meta_buf.data() + offset, k_image_digest_bytes);
                entry.image_digests[static_cast<std::size_t>(i)] = decode_image_digest(raw_img);
                offset += k_image_digest_bytes;
            }

            const std::filesystem::path expected =
                entry_path(entry.tokens, entry.tenant_ns, entry.image_digests, entry.warmed_prefix);
            if (expected.filename() != hp.file_path.filename()) {
                return ProbeStatus::corrupt;
            }

            out = LoadedEntry{
                hp.file_path,
                hp.payload_offset_bytes,
                hp.header.payload_checksum,
                hp.payload_bytes,
                hp.header.last_used_tick,
                hp.mtime_ticks,
                std::move(entry),
            };
            return ProbeStatus::ok;
        } catch (const std::exception&) {
            return ProbeStatus::unreadable;
        }
    }

    ProbeStatus probe_full_entry(const std::filesystem::path& p,
                                 std::optional<LoadedEntry>& out) const {
        out.reset();
        const HeaderProbe hp = probe_header(p);
        if (hp.status != ProbeStatus::ok) return hp.status;
        return load_entry_meta(hp, out);
    }

    void remove_duplicates(std::vector<LoadedEntry>& found) {
        std::unordered_map<std::string, const LoadedEntry*> warmed;
        for (const LoadedEntry& item : found) {
            if (!item.entry.warmed_prefix) continue;
            warmed.emplace(
                os::path_utf8(entry_path(item.entry.tokens, item.entry.tenant_ns,
                                         item.entry.image_digests, false)
                                  .filename()),
                &item);
        }
        for (LoadedEntry& item : found) {
            if (item.entry.warmed_prefix) continue;
            const auto match = warmed.find(os::path_utf8(item.file_path.filename()));
            if (match == warmed.end() ||
                match->second->entry.tenant_ns != item.entry.tenant_ns ||
                match->second->entry.image_digests != item.entry.image_digests ||
                match->second->entry.tokens != item.entry.tokens) {
                continue;
            }
            std::error_code ec;
            std::filesystem::remove(item.file_path, ec);
            if (!ec) item.file_path.clear();
        }
    }

    void scan_existing() {
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        std::error_code ec;
        std::vector<HeaderProbe> own_headers;
        std::vector<PeerFile> peer_files;
        std::size_t own_bytes = 0;
        std::size_t peer_bytes = 0;
        std::size_t swept_files = 0;
        uint64_t swept_bytes = 0;

        auto unlink_file = [&](const std::filesystem::path& p) -> bool {
            const uint64_t raw_sz = std::filesystem::file_size(p, ec);
            const uint64_t sz = ec ? 0u : raw_sz;
            ec.clear();
            if (std::filesystem::remove(p, ec) && !ec) {
                ++swept_files;
                swept_bytes += sz;
                return true;
            }
            return false;
        };

        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            const auto st = entry.symlink_status(ec);
            if (ec || !std::filesystem::is_regular_file(st)) continue;
            const std::filesystem::path p = entry.path();
            const std::string name = os::path_utf8(p.filename());
            if (name.find(".kv.tmp.") != std::string::npos) {
                (void)unlink_file(p);
                continue;
            }
            if (p.extension() != ".kv") continue;
            HeaderProbe inspected = probe_header(p);
            if (inspected.status == ProbeStatus::ok) {
                own_bytes += inspected.payload_bytes;
                own_headers.push_back(std::move(inspected));
            } else if (inspected.status == ProbeStatus::foreign) {
                peer_bytes += inspected.payload_bytes;
                peer_files.push_back(PeerFile{p, inspected.payload_bytes, inspected.mtime_ticks,
                                              inspected.warmed_prefix});
            } else if (inspected.status == ProbeStatus::corrupt) {
                (void)unlink_file(p);
            }
        }

        std::sort(own_headers.begin(), own_headers.end(),
                  [](const HeaderProbe& a, const HeaderProbe& b) {
                      if (a.warmed_prefix != b.warmed_prefix) return !a.warmed_prefix;
                      if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
                      if (a.header.last_used_tick != b.header.last_used_tick) {
                          return a.header.last_used_tick < b.header.last_used_tick;
                      }
                      return os::path_utf8(a.file_path.filename()) <
                             os::path_utf8(b.file_path.filename());
                  });
        sort_peer_files(peer_files);

        std::size_t own_cursor = 0;
        std::size_t peer_cursor = 0;
        while (own_bytes + peer_bytes > budget_bytes_) {
            const bool has_own = (own_cursor < own_headers.size());
            const bool has_peer = (peer_cursor < peer_files.size());
            if (!has_own && !has_peer) break;
            bool evict_peer = false;
            if (has_peer && !has_own) {
                evict_peer = true;
            } else if (has_peer && has_own) {
                const HeaderProbe& own = own_headers[own_cursor];
                const PeerFile& pf = peer_files[peer_cursor];
                evict_peer = (pf.warmed_prefix != own.warmed_prefix)
                                 ? !pf.warmed_prefix
                                 : (pf.mtime_ticks <= own.mtime_ticks);
            }
            if (evict_peer) {
                const PeerFile& pf = peer_files[peer_cursor++];
                if (unlink_file(pf.file_path)) {
                    peer_bytes -= pf.payload_bytes;
                    perf::state().note("tier_disk_lru_evict",
                                       "disk KV parking evicted LRU conversation",
                                       perf::NoteSeverity::info);
                }
            } else {
                HeaderProbe& own = own_headers[own_cursor++];
                if (unlink_file(own.file_path)) {
                    own_bytes -= own.payload_bytes;
                    own.file_path.clear();
                    perf::state().note("tier_disk_lru_evict",
                                       "disk KV parking evicted LRU conversation",
                                       perf::NoteSeverity::info);
                }
            }
        }

        std::vector<LoadedEntry> found;
        found.reserve(own_headers.size());
        for (const HeaderProbe& hp : own_headers) {
            if (hp.file_path.empty()) continue;
            std::optional<LoadedEntry> loaded;
            const ProbeStatus st = load_entry_meta(hp, loaded);
            if (st == ProbeStatus::ok && loaded.has_value()) {
                found.push_back(std::move(*loaded));
            } else if (st == ProbeStatus::corrupt) {
                (void)unlink_file(hp.file_path);
            }
        }

        remove_duplicates(found);
        std::sort(found.begin(), found.end(), [](const LoadedEntry& a, const LoadedEntry& b) {
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
            if (a.header_tick != b.header_tick) return a.header_tick < b.header_tick;
            return os::path_utf8(a.file_path.filename()) < os::path_utf8(b.file_path.filename());
        });

        for (LoadedEntry& item : found) {
            if (item.file_path.empty()) continue;
            const uint64_t id = next_id_++;
            const uint64_t tick = ++clock_;
            auto m = std::make_shared<const Meta>(Meta{
                id,
                std::move(item.entry),
                item.payload_bytes,
                Location::disk,
            });
            live_used_bytes_ += item.payload_bytes;
            slots_.push_back(Slot{id, std::move(item.file_path), item.payload_offset_bytes,
                                  item.payload_checksum, tick, std::move(m),
                                  BlockState::resident_l3, 0});
        }

        if (swept_files > 0) {
            log::info("kv-disk startup sweep reclaimed " + std::to_string(swept_files) +
                      " stale/over-budget .kv artifact(s) (" + std::to_string(swept_bytes) +
                      " bytes)");
        }
    }

    mutable std::mutex mu_;
    std::filesystem::path dir_;
    std::size_t budget_bytes_ = 0;
    Fingerprint fingerprint_{};
    std::size_t live_used_bytes_ = 0;
    std::size_t tombstone_bytes_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::atomic<bool> direct_io_supported_{true};
    std::vector<Slot> slots_;
    std::vector<Tombstone> tombstones_;
    std::vector<uint64_t> evicted_ids_;
};

}

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint) {
    return std::make_unique<DiskStore>(dir, budget_bytes, fingerprint);
}

}  // namespace seppia::tier::disk
