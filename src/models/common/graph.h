#pragma once

#include "core/admission.h"
#include "core/capacity.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::model {

inline constexpr std::size_t k_max_graph_entries = 4;

enum class GraphReplay : std::uint8_t { hit, captured, fallback };

struct GraphCaptureResult {
    GraphReplay status = GraphReplay::fallback;
    const char* error = nullptr;
};

inline void record_graph_result(perf::GraphStats& stats, const GraphCaptureResult& r,
                                const char* fallback_reason = "capture_fallback") {
    if (r.status == GraphReplay::fallback) {
        stats.record_off(r.error ? r.error : fallback_reason, true);
        return;
    }
    if (r.status == GraphReplay::captured) stats.record_capture();
    stats.record_replay();
}

namespace detail {

inline bool is_capture_exception(const std::exception& error) noexcept {
    const auto* device_error = dynamic_cast<const cuda::Error*>(&error);
    if (!device_error) return false;
    const int code = device_error->code();
    return code == cudaErrorStreamCaptureUnsupported ||
           code == cudaErrorStreamCaptureInvalidated ||
           code == cudaErrorStreamCaptureMerge ||
           code == cudaErrorStreamCaptureUnmatched ||
           code == cudaErrorStreamCaptureUnjoined ||
           code == cudaErrorStreamCaptureIsolation ||
           code == cudaErrorStreamCaptureImplicit;
}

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

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
struct GraphCache {
    using Entry = GraphCacheEntry<Key, Payload>;
    static_assert(MaxEntries > 0);
    static_assert(std::is_nothrow_move_constructible_v<Entry> &&
                  std::is_nothrow_move_assignable_v<Entry>);

    std::vector<Entry> entries;
    bool direct_experts = false;
    bool preparing = false;

    GraphCache() { entries.reserve(MaxEntries); }
    ~GraphCache() noexcept { clear(); }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    template <class Fn>
    void prepare(std::size_t floor_bytes, Fn&& dispatch) {
        if (preparing) throw std::logic_error("recursive graph preparation");
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        auto& ledger = cuda::memory_ledger();
        const admission::Resource target{admission::ResourceKind::device, device};
        const admission::Ledger::Budget budget(ledger, {{target, floor_bytes, {}}});
        ledger.refresh(cuda::observe_memory, false, {&target, 1});
        ledger.verify({&target, 1});
        struct Restore {
            bool& active;
            ~Restore() { active = false; }
        } restore{preparing};
        preparing = true;
        dispatch();
    }

    bool contains(const Key& key) const {
        return std::ranges::any_of(entries, [&](const Entry& entry) {
            return entry.direct_experts == direct_experts && entry.key == key;
        });
    }

    void bind_experts(bool direct, Stream stream = nullptr) {
        if (direct_experts == direct) return;
        direct_experts = direct;
        std::vector<Entry> doomed;
        auto it = std::remove_if(entries.begin(), entries.end(), [direct](const Entry& entry) {
            return entry.direct_experts != direct;
        });
        for (auto cur = it; cur != entries.end(); ++cur) {
            doomed.push_back(std::move(*cur));
        }
        entries.erase(it, entries.end());
        if (doomed.empty()) return;
        std::exception_ptr first_err;
        for (auto& entry : doomed) {
            try {
                entry.graph.release();
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
            }
        }
        cuda::trim_graph_mem_pool(stream);
        if (first_err) std::rethrow_exception(first_err);
    }

    void clear(Stream stream = nullptr) noexcept {
        direct_experts = false;
        if (entries.empty()) return;
        entries.clear();
        clock_ = 0;
        cuda::trim_graph_mem_pool(stream);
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
    std::size_t clock_ = 0;
};

enum class GraphUse { replay, prepare };

template <GraphUse mode = GraphUse::prepare, class Key, class Payload, std::size_t MaxEntries,
          class RunFn, class MakePayload = std::nullptr_t>
GraphCaptureResult prepare_graph(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                 Stream stream, RunFn&& run_capture, MakePayload&& make_payload = nullptr,
                                 GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (out_entry) *out_entry = nullptr;
    if constexpr (mode == GraphUse::prepare) {
        if (auto* hit = cache.find(key)) {
            if (!hit->graph.has_replayed()) hit->graph.launch(stream);
            hit->is_required = true;
            if (out_entry) *out_entry = hit;
            return {GraphReplay::hit, nullptr};
        }
    }

    auto* slot = cache.vacancy();
    GraphCacheEntry<Key, Payload> next{.key = key, .graph = {},
                                       .is_required = mode != GraphUse::replay,
                                       .direct_experts = cache.direct_experts};
    try {
        next.graph.capture(stream, std::forward<RunFn>(run_capture));
        if constexpr (!std::is_same_v<MakePayload, std::nullptr_t>) next.payload = make_payload();
        next.graph.instantiate(stream);
        next.graph.launch(stream);
    } catch (const cuda::Error& error) {
        if constexpr (mode != GraphUse::replay) {
            throw;
        } else {
            if (cache.preparing || !detail::is_capture_exception(error)) throw;
            (void)cudaGetLastError();
            next.graph.reset();
            return {GraphReplay::fallback, cudaGetErrorName(cudaErrorStreamCaptureUnsupported)};
        }
    } catch (const admission::Exhausted&) {
        if constexpr (mode != GraphUse::replay) {
            throw;
        } else {
            if (cache.preparing) throw;
            next.graph.reset();
            cuda::trim_graph_mem_pool(stream);
            return {GraphReplay::fallback, "vram_pressure"};
        }
    }

    cache.touch(next);
    if (slot) {
        perf::state().note("step_graph_lru_evict",
                           "step graph cache full; evicting least-recently-used graph");
        slot->graph.release();
        *slot = std::move(next);
    } else {
        slot = &cache.entries.emplace_back(std::move(next));
    }
    if (out_entry) *out_entry = slot;
    return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayload = std::nullptr_t>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     Stream stream, RunFn&& run_capture, MakePayload&& make_payload = nullptr,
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

template <class Key, class Payload, std::size_t MaxEntries, class RunFn>
GraphCaptureResult replay_or_emit(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                  cudaStream_t stream, perf::GraphStats& metric,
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

}  // namespace seppia::model
