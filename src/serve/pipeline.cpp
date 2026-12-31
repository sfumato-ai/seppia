#include "serve/pipeline.h"

#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "serve/history.h"
#include "serve/reactor.h"
#include "serve/router.h"
#include "text/grammar.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>

namespace seppia::serve {
namespace {

constexpr uint64_t k_sip_k0 = 0x7365707069613234ULL;
constexpr uint64_t k_sip_k1 = 0x7072656669786873ULL;
constexpr std::size_t k_prefix_hash_max_tokens = 256;

uint64_t rotl64(uint64_t x, int b) noexcept { return (x << b) | (x >> (64 - b)); }

void sip_round(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
}

uint64_t siphash_sv(uint64_t k0, uint64_t k1, std::string_view sv) noexcept {
    return siphash24(
        k0, k1, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sv.data()), sv.size()));
}

uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    return v;
}

uint64_t random_nonzero_u64(uint64_t fallback_seed) noexcept {
    std::array<std::byte, 8> raw{};
    if (os::try_random_bytes(raw)) {
        uint64_t v = 0;
        std::memcpy(&v, raw.data(), sizeof(v));
        if (v != 0) return v;
    }
    static std::atomic<uint64_t> counter{1};
    const uint64_t c = counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t mixed = math::splitmix64(fallback_seed ^ (c * 0x9E3779B97F4A7C15ULL));
    return mixed != 0 ? mixed : 1ULL;
}

}  // namespace

uint64_t siphash24(uint64_t k0, uint64_t k1, std::span<const uint8_t> data) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    const std::size_t nblocks = data.size() / 8;
    for (std::size_t i = 0; i < nblocks; ++i) {
        const uint64_t m = load_le64(data.data() + i * 8);
        v3 ^= m;
        sip_round(v0, v1, v2, v3);
        sip_round(v0, v1, v2, v3);
        v0 ^= m;
    }
    uint64_t b = static_cast<uint64_t>(data.size()) << 56;
    const uint8_t* tail = data.data() + nblocks * 8;
    const std::size_t rem = data.size() & 7;
    for (std::size_t i = 0; i < rem; ++i) b |= static_cast<uint64_t>(tail[i]) << (i * 8);
    v3 ^= b;
    sip_round(v0, v1, v2, v3);
    sip_round(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xff;
    for (int i = 0; i < 4; ++i) sip_round(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

std::array<uint64_t, 2> Zdr::csprng_salt() {
    std::array<uint64_t, 2> out{0, 0};
    std::array<std::byte, 16> raw{};
    for (int attempt = 0; attempt < 8; ++attempt) {
        os::random_bytes(raw);
        std::memcpy(out.data(), raw.data(), raw.size());
        if (out[0] != 0 || out[1] != 0) return out;
    }
    out[0] = k_sip_k0;
    out[1] = k_sip_k1;
    return out;
}

const std::array<uint64_t, 2>& Zdr::process_salt() noexcept {
    static const std::array<uint64_t, 2> salt = []() noexcept {
        std::array<uint64_t, 2> out{0, 0};
        std::array<std::byte, 16> raw{};
        if (os::try_random_bytes(raw)) {
            std::memcpy(out.data(), raw.data(), raw.size());
            if (out[0] != 0 || out[1] != 0) return out;
        }
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const uint64_t pid = os::process_id();
        out[0] = math::splitmix64(k_sip_k0 ^ now ^ pid);
        out[1] = math::splitmix64(k_sip_k1 ^ (now * 0x9E3779B97F4A7C15ULL) ^ pid);
        if (out[0] == 0 && out[1] == 0) {
            out[0] = k_sip_k0;
            out[1] = k_sip_k1;
        }
        return out;
    }();
    return salt;
}

Zdr Zdr::make(bool enabled) { return Zdr{.enabled = enabled, .salt = csprng_salt()}; }

bool Zdr::active() const noexcept { return enabled || log::is_zdr(); }

std::string Zdr::redact_error(std::string_view msg) const {
    return active() ? log::sanitize_error_for_log(msg) : std::string(msg);
}

std::string Zdr::redact_internal(std::string_view prefix, std::string_view msg) const {
    if (active()) return std::string("internal error");
    std::string out;
    out.reserve(prefix.size() + msg.size());
    out.append(prefix).append(msg);
    return out;
}

tier::TenantKey Zdr::derive_tenant(std::string_view cache_ns_header,
                                   std::string_view presented_api_key,
                                   tier::CacheIsolation isolation) const noexcept {
    const std::array<uint64_t, 2>& pk = (salt[0] != 0 || salt[1] != 0) ? salt : process_salt();
    if (active()) return tier::TenantKey{random_nonzero_u64(pk[0] ^ pk[1]), false};
    if (isolation == tier::CacheIsolation::off) return tier::TenantKey{0, false};
    const std::string_view key = parse::trim_ascii(presented_api_key);
    const std::string_view raw = parse::trim_ascii(cache_ns_header);
    if (!raw.empty()) {
        uint64_t k0 = pk[0];
        uint64_t k1 = pk[1];
        if (!key.empty()) {
            const uint64_t key_tag = siphash_sv(pk[1], pk[0], key);
            k0 ^= key_tag;
            k1 ^= key_tag * 0x9E3779B97F4A7C15ULL;
        }
        const uint64_t h = siphash_sv(k0, k1, raw);
        return tier::TenantKey{h != 0 ? h : 1ULL, true};
    }
    if (isolation == tier::CacheIsolation::tenant) {
        if (key.empty()) return tier::TenantKey{0, false};
        const uint64_t h = siphash_sv(pk[1], pk[0], key);
        return tier::TenantKey{h != 0 ? h : 1ULL, true};
    }
    return tier::TenantKey{0, true};
}

tier::TenantKey derive_tenant_key(std::string_view cache_ns_header,  // dead-wiring-ok: public-api
                                  std::string_view presented_api_key,
                                  tier::CacheIsolation isolation) noexcept {
    return Zdr{false, Zdr::process_salt()}.derive_tenant(cache_ns_header, presented_api_key,
                                                         isolation);
}

std::string compute_prefix_hash_hex(std::string_view model_id, uint64_t tenant_ns,
                                    std::span<const int32_t> prompt_ids, uint64_t model_hash,
                                    uint64_t edit_hash) {
    const std::size_t n = std::min(prompt_ids.size(), k_prefix_hash_max_tokens);
    std::vector<uint8_t> buf;
    buf.reserve(model_id.size() + 25 + n * 4);
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(model_id.data()),
               reinterpret_cast<const uint8_t*>(model_id.data() + model_id.size()));
    buf.push_back(0);
    auto push_le = [&](uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
    };
    push_le(tenant_ns, 8);
    push_le(model_hash, 8);
    push_le(edit_hash, 8);
    for (std::size_t i = 0; i < n; ++i) push_le(static_cast<uint32_t>(prompt_ids[i]), 4);
    return os::hex_u64(siphash24(k_sip_k0, k_sip_k1, buf));
}

std::string resolve_request_id(std::string_view incoming, bool& invalid_crlf) {
    invalid_crlf = false;
    if (incoming.empty()) return random_request_id();
    for (unsigned char c : incoming) {
        if (c == '\r' || c == '\n') {
            invalid_crlf = true;
            return {};
        }
    }
    if (incoming.size() > 128) return random_request_id();
    for (unsigned char c : incoming) {
        if (c < 0x21 || c > 0x7E) return random_request_id();
    }
    return std::string(incoming);
}

Caches::Caches(Zdr zdr, ImageCacheConfig image_cfg, ModelRouter* router,
               StatsHistory* history) noexcept
    : zdr_(zdr),
      image_cache_(ImageCacheConfig{
          .enabled = image_cfg.enabled && !zdr.active(),
          .max_entries = image_cfg.max_entries,
          .max_bytes = image_cfg.max_bytes,
      }),
      router_(router),
      history_(history) {}

void Caches::suppress_grammar_if_zdr(text::GrammarCache& grammar) const noexcept {
    if (zdr_.active()) grammar.clear_cache();
}

void Caches::record_request(RequestRecord record) {
    if (history_) history_->record_request(std::move(record));
}

void Caches::clear_transient() noexcept { image_cache_.clear(); }

RouterStatus Caches::clear_all(std::string_view model_id, tier::TierMask mask, CancelToken cancel,
                               std::optional<double> timeout_s) {
    clear_transient();
    if (!router_) return {RouterError::none, {}};
    return router_->clear_caches(model_id, mask, cancel, timeout_s);
}

void Caches::disable() noexcept { image_cache_.set_enabled(false); }

CacheCounts Caches::counts() const {
    const ImageCacheStats img = image_cache_.stats();
    return CacheCounts{
        .image_entries = img.entries,
        .image_bytes = img.bytes,
        .history_requests = history_ ? history_->recent_request_count() : 0u,
        .log_entries = zdr_.active() ? 0u : log::recent(200).size(),
    };
}

}  // namespace seppia::serve
