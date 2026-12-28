#pragma once

#include "core/checked.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "mem/admission.h"
#include "models/common/graph_key.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::models {

namespace detail {

int current_graph_device();
const char* capture_unsupported_reason(const std::exception& error) noexcept;

}  // namespace detail

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
    Key key{};
    Payload payload{};
    cuda::Graph graph;
    std::size_t last_use = 0;
    bool is_required = false;
    bool direct_experts = false;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries,
          bool EnforceStepKey = false>
struct GraphCache {
    using Entry = GraphCacheEntry<Key, Payload>;
    static_assert(MaxEntries > 0);
    static_assert(!EnforceStepKey || StepKeyLike<Key>,
                  "StepGraphCache key must satisfy StepKeyLike");
    static_assert(std::is_nothrow_move_constructible_v<Entry> &&
                  std::is_nothrow_move_assignable_v<Entry>);

    std::vector<Entry> entries;
    bool direct_experts = false;
    bool preparing = false;

    GraphCache() { entries.reserve(MaxEntries); }
    ~GraphCache() noexcept {
        if (!entries.empty()) release_all_noexcept();
    }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    void seal() noexcept { sealed_ = true; }
    bool is_sealed() const noexcept { return sealed_; }

    template <class Fn>
    void prepare(std::size_t floor_bytes, Fn&& dispatch) {
        if (preparing) throw std::logic_error("recursive graph preparation");
        const int device = detail::current_graph_device();
        auto& ledger = cuda::memory_ledger();
        const admission::Resource target{admission::ResourceKind::device, device};
        const admission::Ledger::Budget budget(ledger, {{target, floor_bytes, {}}});
        ledger.refresh(cuda::observe_memory, false, {&target, 1});
        ledger.verify({&target, 1});
        core::ScopedRestore restore_preparing(preparing, true);
        dispatch();
    }

    bool contains(const Key& key) const {
        return std::ranges::any_of(entries, [&](const Entry& entry) {
            return entry.direct_experts == direct_experts && entry.key == key;
        });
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
        cuda::release_graphs_and_trim(stream, [&] {
            for (auto& entry : entries) {
                if (pred(entry)) entry.graph.destroy_handles();
            }
        });
        std::erase_if(entries, pred);
    }

    void bind_experts(bool direct, Stream stream, bool trim_inactive = false) {
        if (direct_experts != direct) direct_experts = direct;
        if (trim_inactive) {
            trim_where([direct](const Entry& entry) { return entry.direct_experts != direct; },
                       stream);
        }
    }

    void clear(Stream stream) noexcept {
        cuda::release_graphs_and_trim(stream, [&] {
            for (auto& entry : entries) entry.graph.destroy_handles();
        });
        entries.clear();
        clock_ = 0;
        sealed_ = false;
    }

    Entry* find(const Key& key) {
        const auto it = std::ranges::find_if(entries, [&](const Entry& entry) {
            return entry.direct_experts == direct_experts && entry.key == key;
        });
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
        if (entries.size() < MaxEntries) return nullptr;
        Entry* victim = nullptr;
        for (auto& entry : entries) {
            if (entry.is_required) continue;
            if (!victim || entry.last_use < victim->last_use) victim = &entry;
        }
        if (!victim) {
            throw admission::Exhausted({admission::ResourceKind::graph_keys},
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

    std::size_t clock_ = 0;
    bool sealed_ = false;
};

template <class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
using StepGraphCache = GraphCache<StepKey, Payload, MaxEntries, true>;

enum class GraphUse { replay, prepare };

template <GraphUse mode = GraphUse::prepare, class Key, class Payload, std::size_t MaxEntries,
          bool EnforceStepKey, class RunFn, class MakePayload = std::nullptr_t>
GraphCaptureResult prepare_graph(GraphCache<Key, Payload, MaxEntries, EnforceStepKey>& cache,
                                 const Key& key, Stream stream, RunFn&& run_capture,
                                 MakePayload&& make_payload = nullptr,
                                 GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (out_entry) *out_entry = nullptr;
    if constexpr (mode == GraphUse::prepare) {
        if (auto* hit = cache.find(key)) {
            if (!hit->graph.has_replayed()) hit->graph.launch(stream);
            hit->is_required = true;
            if (out_entry) *out_entry = hit;
            return {GraphReplay::hit, nullptr};
        }
    } else if (cache.is_sealed() && !cache.preparing) {
        perf::state().note("graph_live_capture_blocked",
                           "post-seal live graph capture rejected; falling back to eager");
        return {GraphReplay::fallback, "graph_cache_sealed"};
    }

    GraphCacheEntry<Key, Payload>* slot = nullptr;
    GraphCacheEntry<Key, Payload> next{
        .key = key,
        .graph = {},
        .is_required = mode != GraphUse::replay,
        .direct_experts = cache.direct_experts,
    };
    try {
        slot = cache.vacancy();
        next.graph.capture(stream, std::forward<RunFn>(run_capture));
        if constexpr (!std::is_same_v<MakePayload, std::nullptr_t>) next.payload = make_payload();
        next.graph.instantiate(stream);
        if constexpr (mode == GraphUse::replay) {
            if (!cache.preparing) perf::state().record_live_graph_inst();
        }
        next.graph.launch(stream);
    } catch (const admission::Exhausted& error) {
        if constexpr (mode != GraphUse::replay) {
            throw;
        } else {
            if (cache.preparing) throw;
            const bool already_executed = next.graph.has_replayed();
            cuda::release_graphs_and_trim(stream, [&] { next.graph.destroy_handles(); });
            const char* const reason = error.resource.kind == admission::ResourceKind::graph_keys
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
            cuda::trim_device_mem_pools(stream);
            return {GraphReplay::fallback, capture_err};
        }
    }

    cache.touch(next);
    if (slot) {
        perf::state().note("step_graph_lru_evict",
                           "step graph cache full; evicting least-recently-used graph");
        cuda::release_graphs_and_trim(stream, [&] { slot->graph.destroy_handles(); });
        *slot = std::move(next);
    } else {
        slot = &cache.entries.emplace_back(std::move(next));
    }
    if (out_entry) *out_entry = slot;
    return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, bool EnforceStepKey, class RunFn,
          class MakePayload = std::nullptr_t>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries, EnforceStepKey>& cache,
                                     const Key& key, Stream stream, RunFn&& run_capture,
                                     MakePayload&& make_payload = nullptr,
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

template <class Key, class Payload, std::size_t MaxEntries, bool EnforceStepKey, class RunFn>
GraphCaptureResult replay_or_emit(GraphCache<Key, Payload, MaxEntries, EnforceStepKey>& cache,
                                  const Key& key, Stream stream, perf::GraphStats& metric,
                                  const char* fallback_note_tag, const char* fallback_reason,
                                  RunFn&& emit_body) {
    const GraphCaptureResult replay = capture_or_replay(cache, key, stream, emit_body);
    const char* const reason = replay.error ? replay.error : fallback_reason;
    if (replay.status == GraphReplay::fallback) {
        perf::state().note(fallback_note_tag, reason);
        emit_body();
    }
    record_graph_result(metric, replay, reason);
    return replay;
}

}  // namespace seppia::models
