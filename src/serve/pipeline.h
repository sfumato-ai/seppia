#pragma once

#include "core/os.h"
#include "seppia/engine.h"
#include "serve/media.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::text {
class GrammarCache;
}

namespace seppia::serve {

class ModelRouter;
class StatsHistory;
struct RequestRecord;
struct RouterResult;

// Lock-order race/deadlock fence: stop_mu -> drain_mu -> router_mu_ -> slot_mu -> loop_mu_ -> kv_pool_mu_ -> tier_mu_.

enum class PumpStatus : uint8_t {
    more = 0,
    eof_clean = 1,
    abort_close = 2,
};

struct WriteBuf {
    std::string data;
    std::size_t head = 0;

    std::size_t pending() const noexcept {
        return head < data.size() ? (data.size() - head) : 0u;
    }
    bool empty() const noexcept { return head >= data.size(); }
    std::span<const std::byte> readable() const noexcept {
        return {reinterpret_cast<const std::byte*>(data.data() + head), pending()};
    }
    std::size_t capacity() const noexcept { return data.capacity(); }

    void advance(std::size_t n) noexcept;
    void compact() noexcept;
    void append(std::string_view src);
    void append_owned(std::string src);
    void append_chunked(std::string_view payload);
    void clear_and_trim(std::size_t max_keep_capacity) noexcept;
};

static_assert(!std::is_polymorphic_v<WriteBuf>);

class TaskPool {
  public:
    TaskPool(int num_threads, std::string_view label,
             std::size_t max_pending = std::numeric_limits<std::size_t>::max());
    ~TaskPool() noexcept;

    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    uint64_t alloc_id() noexcept;
    bool submit(uint64_t id, std::function<void()> fn);
    bool submit(std::function<void()> fn);
    bool cancel_queued(uint64_t id) noexcept;
    void stop() noexcept;

    int thread_count() const noexcept { return thread_count_.load(std::memory_order_acquire); }
    uint64_t caught_exceptions() const noexcept {  // dead-wiring-ok: test-hook
        return caught_exceptions_.load(std::memory_order_acquire);
    }

  private:
    void worker() noexcept;

    const std::string label_;
    const std::size_t max_pending_;
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint64_t> caught_exceptions_{0};
    std::atomic<int> thread_count_{0};
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_in_progress_ = false;
    bool stopped_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, std::function<void()>>> tasks_;
    bool stopping_ = false;
    std::vector<std::thread> threads_;
};

using ParsePool = TaskPool;
using MediaFetchPool = TaskPool;
using SwapPool = TaskPool;

uint64_t siphash24(uint64_t k0, uint64_t k1, std::span<const uint8_t> data) noexcept;

struct Zdr {
    bool enabled = false;
    std::array<uint64_t, 2> salt{0, 0};

    static std::array<uint64_t, 2> csprng_salt();
    static const std::array<uint64_t, 2>& process_salt() noexcept;
    static Zdr make(bool enabled = false);

    bool active() const noexcept;
    bool allows_cache() const noexcept { return !active(); }
    bool allows_remote_fetch() const noexcept { return !active(); }
    bool allows_telemetry_payload() const noexcept { return !active(); }
    bool should_cache_prompt(bool requested) const noexcept { return !active() && requested; }

    std::string redact_error(std::string_view msg) const;
    std::string redact_internal(std::string_view prefix, std::string_view msg) const;
    tier::TenantKey derive_tenant(
        std::string_view cache_ns_header, std::string_view presented_api_key,
        tier::CacheIsolation isolation = tier::CacheIsolation::tenant) const noexcept;
};

static_assert(std::is_trivially_copyable_v<Zdr> && !std::is_polymorphic_v<Zdr>);

tier::TenantKey derive_tenant_key(
    std::string_view cache_ns_header, std::string_view presented_api_key,
    tier::CacheIsolation isolation = tier::CacheIsolation::tenant) noexcept;
std::string compute_prefix_hash_hex(std::string_view model_id, uint64_t tenant_ns,
                                    std::span<const int32_t> prompt_ids, uint64_t model_hash = 0,
                                    uint64_t edit_hash = 0);
std::string resolve_request_id(std::string_view incoming, bool& invalid_crlf);

struct CacheCounts {
    std::size_t image_entries = 0;
    std::size_t image_bytes = 0;
    std::size_t history_requests = 0;
    std::size_t log_entries = 0;
};

class Caches {
  public:
    Caches(Zdr zdr, ImageCacheConfig image_cfg = {}, ModelRouter* router = nullptr,
           StatsHistory* history = nullptr) noexcept;

    Caches(const Caches&) = delete;
    Caches& operator=(const Caches&) = delete;

    const Zdr& zdr() const noexcept { return zdr_; }
    bool is_zdr() const noexcept { return zdr_.active(); }

    ImageCache& image_cache() noexcept { return image_cache_; }
    const ImageCache& image_cache() const noexcept { return image_cache_; }
    ImageCache* image_cache_for_request() noexcept {
        return zdr_.allows_cache() ? &image_cache_ : nullptr;
    }

    bool allow_prompt_cache(bool requested) const noexcept {
        return zdr_.should_cache_prompt(requested);
    }
    tier::TenantKey derive_tenant(std::string_view cache_ns_header,
                                  std::string_view presented_api_key,
                                  tier::CacheIsolation isolation) const noexcept {
        return zdr_.derive_tenant(cache_ns_header, presented_api_key, isolation);
    }

    void suppress_grammar_if_zdr(text::GrammarCache& grammar) const noexcept;
    void record_request(RequestRecord record);
    void clear_transient() noexcept;
    RouterResult clear_all(std::string_view model_id = {},
                           tier::TierMask mask = tier::TierMask::all, CancelToken cancel = {},
                           std::optional<double> timeout_s = std::nullopt);
    void disable() noexcept;
    CacheCounts counts() const;

  private:
    Zdr zdr_;
    ImageCache image_cache_;
    ModelRouter* router_ = nullptr;
    StatsHistory* history_ = nullptr;
};

}  // namespace seppia::serve
