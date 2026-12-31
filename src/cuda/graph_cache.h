#pragma once

#include "core/check.h"
#include "core/checked.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "mem/admission.h"
#include "seppia/types.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::cuda {

inline constexpr std::size_t k_default_graph_cache_entries = 4;

enum class GraphReplay : std::uint8_t { hit, captured, fallback, executed_uncached };

struct GraphOutcome {
    GraphReplay status = GraphReplay::fallback;
    const char* error = nullptr;
};

inline void record_graph_outcome(perf::GraphStats& stats, const GraphOutcome& r,
                                 const char* fallback_reason = "capture_fallback") {
    if (r.status == GraphReplay::fallback) {
        stats.record_off(r.error ? r.error : fallback_reason, true);
        return;
    }
    if (r.status == GraphReplay::executed_uncached) {
        stats.record_off(r.error ? r.error : "vram_pressure", true);
        return;
    }
    if (r.status == GraphReplay::captured) stats.record_capture();
    stats.record_replay();
}

namespace detail {

int current_graph_device();
const char* capture_unsupported_reason(const std::exception& error) noexcept;

template <class Key>
concept FormattableGraphKey = requires(const Key& key, char* buf, std::size_t cap) {
    { format_graph_key(key, buf, cap) } noexcept -> std::convertible_to<std::size_t>;
};

template <class Key>
concept PartitionedGraphKey = requires(const Key& key) {
    { graph_key_partition(key) } noexcept -> std::convertible_to<std::uint8_t>;
};

template <class Key>
constexpr std::uint8_t key_partition_index(const Key& key) noexcept {
    if constexpr (PartitionedGraphKey<Key>) {
        const std::uint8_t partition = graph_key_partition(key);
        return partition < 64u ? partition : std::uint8_t{63};
    } else {
        return std::uint8_t{0};
    }
}

template <class Key>
void note_sealed_key_miss(const Key& key) {
    if constexpr (FormattableGraphKey<Key>) {
        char buf[256]{};
        const std::size_t len = format_graph_key(key, buf, sizeof(buf));
        if (len > 0u) {
            perf::state().note("graph_live_capture_blocked", buf);
            return;
        }
    }
    perf::state().note("graph_live_capture_blocked",
                       "post-seal live graph capture rejected; falling back to eager");
}

}  // namespace detail

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
    Key key{};
    Payload payload{};
    Graph graph;
    std::size_t last_use = 0;
    bool is_required = false;
};

template <class Key, class Payload = std::monostate>
struct GraphCache {
    using Entry = GraphCacheEntry<Key, Payload>;
    static_assert(std::is_nothrow_move_constructible_v<Entry> &&
                  std::is_nothrow_move_assignable_v<Entry>);

    std::vector<Entry> entries;
    bool preparing = false;

    explicit GraphCache(std::size_t max_entries = k_default_graph_cache_entries)
        : max_entries_(max_entries > 0 ? max_entries : 1) {
        entries.reserve(max_entries_);
    }
    ~GraphCache() noexcept {
        if (!entries.empty()) release_all_noexcept();
    }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    std::size_t max_entries() const noexcept { return max_entries_; }
    void set_max_entries(std::size_t max_entries) {
        const std::size_t cap = std::max<std::size_t>(1, max_entries);
        SEPPIA_CHECK(cap >= entries.size(),
                     "cuda::GraphCache::set_max_entries: capacity smaller than live entries");
        max_entries_ = cap;
        entries.reserve(max_entries_);
    }
    std::size_t size() const noexcept { return entries.size(); }
    bool is_preparing() const noexcept { return preparing; }
    void seal() noexcept { sealed_partitions_ = ~std::uint64_t{0}; }
    void unseal_partition(std::uint8_t partition) noexcept {
        if (partition < 64u) sealed_partitions_ &= ~(std::uint64_t{1} << partition);
    }
    bool is_sealed() const noexcept { return sealed_partitions_ != 0u; }
    bool is_partition_sealed(std::uint8_t partition) const noexcept {
        return partition < 64u && (sealed_partitions_ & (std::uint64_t{1} << partition)) != 0u;
    }
    bool is_sealed(const Key& key) const noexcept {
        return is_partition_sealed(detail::key_partition_index(key));
    }

    template <class Fn>
    void prepare(std::size_t floor_bytes, Fn&& dispatch) {
        if (preparing) throw std::logic_error("recursive graph preparation");
        const int device = detail::current_graph_device();
        auto& ledger = memory_ledger();
        const mem::Resource target{mem::ResourceKind::device, device};
        const mem::CeilingScope budget(ledger, {{target, floor_bytes, {}}});
        ledger.refresh(observe_memory, false, {&target, 1});
        ledger.verify({&target, 1});
        core::ScopedRestore restore_preparing(preparing, true);
        dispatch();
    }

    bool contains(const Key& key) const {
        return std::ranges::any_of(entries, [&](const Entry& entry) { return entry.key == key; });
    }

    template <class Pred>
    bool any_of(Pred&& pred) const {
        return std::ranges::any_of(entries, std::forward<Pred>(pred));
    }

    template <class Pred>
    void trim_where(Pred&& pred, Stream stream) {
        bool any = false;
        for (const auto& entry : entries) {
            if (pred(entry)) {
                any = true;
                break;
            }
        }
        if (!any) return;
        const auto close_matching = [&] {
            for (auto& entry : entries) {
                if (pred(entry)) entry.graph.close();
            }
        };
        release_graphs_and_trim(stream, close_matching);
        std::erase_if(entries, pred);
    }

    void clear(Stream stream) noexcept {
        const auto close_all = [&] {
            for (auto& entry : entries) entry.graph.close();
        };
        release_graphs_and_trim(stream, close_all);
        entries.clear();
        clock_ = 0;
        sealed_partitions_ = 0;
    }

    Entry* find(const Key& key) {
        const auto it =
            std::ranges::find_if(entries, [&](const Entry& entry) { return entry.key == key; });
        return it == entries.end() ? nullptr : &*it;
    }

    bool prepared(const Key& key) {
        const auto* entry = find(key);
        return entry && entry->is_required && entry->graph.has_replayed();
    }

    void touch(Entry& entry) {
        if (entry.is_required) return;
        if (preparing) entry.is_required = true;
        else entry.last_use = clock_ = checked::add(clock_, 1);
    }

    Entry* vacancy() {
        if (entries.size() < max_entries_) return nullptr;
        Entry* victim = nullptr;
        for (auto& entry : entries) {
            if (entry.is_required) continue;
            if (!victim || entry.last_use < victim->last_use) victim = &entry;
        }
        if (!victim) {
            throw mem::Exhausted({mem::ResourceKind::graph_keys},
                                 "required graph keys exceed cache capacity");
        }
        return victim;
    }

  private:
    void release_all_noexcept() noexcept {
        for (auto& entry : entries) entry.graph.reset();
        entries.clear();
        clock_ = 0;
    }

    std::size_t max_entries_ = k_default_graph_cache_entries;
    std::size_t clock_ = 0;
    std::uint64_t sealed_partitions_ = 0;
};

enum class GraphUse { replay, prepare };

template <GraphUse mode = GraphUse::prepare, class Key, class Payload, class RunFn,
          class MakePayload = std::nullptr_t>
GraphOutcome prepare_graph(GraphCache<Key, Payload>& cache, const Key& key, Stream stream,
                           RunFn&& run_capture, MakePayload&& make_payload = nullptr,
                           GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (out_entry) *out_entry = nullptr;
    if constexpr (mode == GraphUse::prepare) {
        if (auto* hit = cache.find(key)) {
            if (!hit->graph.has_replayed()) hit->graph.launch(stream);
            hit->is_required = true;
            if (out_entry) *out_entry = hit;
            return {GraphReplay::hit, nullptr};
        }
    } else if (cache.is_sealed(key) && !cache.preparing) {
        detail::note_sealed_key_miss(key);
        return {GraphReplay::fallback, "graph_cache_sealed"};
    }

    GraphCacheEntry<Key, Payload>* slot = nullptr;
    GraphCacheEntry<Key, Payload> next{
        .key = key,
        .graph = {},
        .is_required = mode != GraphUse::replay,
    };
    try {
        slot = cache.vacancy();
        auto capture_body = [&] { run_capture(); };
        next.graph.capture(stream, capture_body);
        if constexpr (!std::is_same_v<MakePayload, std::nullptr_t>) next.payload = make_payload();
        next.graph.instantiate(stream);
        if constexpr (mode == GraphUse::replay) {
            if (!cache.preparing) perf::state().record_live_graph_inst();
        }
        next.graph.launch(stream);
    } catch (const mem::Exhausted& error) {
        if constexpr (mode != GraphUse::replay) {
            throw;
        } else {
            if (cache.preparing) throw;
            const bool already_executed = next.graph.has_replayed();
            const auto close_next = [&] { next.graph.close(); };
            release_graphs_and_trim(stream, close_next);
            const char* const reason = error.resource.kind == mem::ResourceKind::graph_keys
                                           ? "graph_cache_full"
                                           : "vram_pressure";
            if (already_executed) {
                perf::state().note("graph_uncached_pressure",
                                   "step graph executed then evicted under VRAM pressure");
                return {GraphReplay::executed_uncached, reason};
            }
            return {GraphReplay::fallback, reason};
        }
    } catch (const std::exception& error) {
        if constexpr (mode != GraphUse::replay) {
            throw;
        } else {
            const char* capture_err = detail::capture_unsupported_reason(error);
            if (cache.preparing || capture_err == nullptr) throw;
            next.graph.reset();
            trim_device_mem_pools(stream);
            return {GraphReplay::fallback, capture_err};
        }
    }

    cache.touch(next);
    if (slot) {
        perf::state().note("step_graph_lru_evict",
                           "step graph cache full; evicting least-recently-used graph");
        const auto close_slot = [&] { slot->graph.close(); };
        release_graphs_and_trim(stream, close_slot);
        *slot = std::move(next);
    } else {
        slot = &cache.entries.emplace_back(std::move(next));
    }
    if (out_entry) *out_entry = slot;
    return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, class RunFn, class MakePayload = std::nullptr_t>
GraphOutcome capture_or_replay(GraphCache<Key, Payload>& cache, const Key& key, Stream stream,
                               RunFn&& run_capture, MakePayload&& make_payload = nullptr,
                               GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (auto* hit = cache.find(key)) {
        hit->graph.launch(stream);
        cache.touch(*hit);
        if (out_entry) *out_entry = hit;
        return {GraphReplay::hit, nullptr};
    }
    return prepare_graph<GraphUse::replay>(cache, key, stream, std::forward<RunFn>(run_capture),
                                           std::forward<MakePayload>(make_payload), out_entry);
}

template <class Key, class Payload, class RunFn>
GraphOutcome replay_or_emit(GraphCache<Key, Payload>& cache, const Key& key, Stream stream,
                            perf::GraphStats& metric, const char* fallback_note_tag,
                            const char* fallback_reason, RunFn&& emit_body) {
    const GraphOutcome replay = capture_or_replay(cache, key, stream, emit_body);
    const char* const reason = replay.error ? replay.error : fallback_reason;
    if (replay.status == GraphReplay::fallback) {
        const bool already_noted_sealed =
            replay.error != nullptr && std::string_view(replay.error) == "graph_cache_sealed";
        if (!already_noted_sealed) perf::state().note(fallback_note_tag, reason);
        emit_body();
    }
    record_graph_outcome(metric, replay, reason);
    return replay;
}

}  // namespace seppia::cuda
