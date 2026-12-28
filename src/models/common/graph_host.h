#pragma once

#include "mem/admission.h"
#include "core/checked.h"
#include "core/perf.h"
#include "seppia/types.h"

#include <algorithm>
#include <concepts>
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

enum class StepHeadKind : std::uint8_t { dense_logits = 0, pruned_argmax = 1, pruned_topk = 2 };

enum class StepKind : std::uint8_t {
    linear_decode = 0,
    wide_verify = 1,
    batch_verify = 2,
    solo_verify_only = 3,
    solo_drafter_mega = 4,
};

struct StepKey {
    std::uint16_t bucket_rows = 0;
    std::uint16_t bucket_slots = 0;
    std::uint8_t head_kind = 0;
    std::uint8_t step_kind = 0;
    std::uint8_t kv_format = 0;
    std::uint8_t flags = 0;
    std::uint32_t kv_generation = 0;
    std::int32_t device_index = 0;
    std::uint64_t active_lora_hash = 0;
    std::uint64_t edit_plan_hash = 0;
    std::uint64_t family_bits = 0;

    bool operator==(const StepKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepKey>);
static_assert(!std::is_polymorphic_v<StepKey>);

template <class K>
concept StepKeyLike =
    std::is_trivially_copyable_v<K> && !std::is_polymorphic_v<K> && requires(const K& k) {
        k.bucket_rows;
        k.bucket_slots;
        k.head_kind;
        k.step_kind;
        k.kv_format;
        k.flags;
        k.kv_generation;
        k.active_lora_hash;
        k.edit_plan_hash;
        k.device_index;
        k.family_bits;
        { k == k } -> std::convertible_to<bool>;
    };
static_assert(StepKeyLike<StepKey>);

enum class GraphReplay : std::uint8_t { hit, captured, fallback, executed_uncached };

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
    if (r.status == GraphReplay::executed_uncached) {
        stats.record_off(r.error ? r.error : "vram_pressure", true);
        return;
    }
    if (r.status == GraphReplay::captured) stats.record_capture();
    stats.record_replay();
}

template <class Key, class Payload, class GraphHandle>
struct BasicGraphCacheEntry {
    Key key{};
    Payload payload{};
    GraphHandle graph;
    std::size_t last_use = 0;
    bool is_required = false;
    bool direct_experts = false;
};

template <class Key, class Payload, std::size_t MaxEntries, class GraphHandle, class Ops,
          bool EnforceStepKey = false>
struct BasicGraphCache {
    using Entry = BasicGraphCacheEntry<Key, Payload, GraphHandle>;
    static_assert(MaxEntries > 0);
    static_assert(!EnforceStepKey || StepKeyLike<Key>,
                  "StepGraphCache key must satisfy StepKeyLike");
    static_assert(std::is_nothrow_move_constructible_v<Entry> &&
                  std::is_nothrow_move_assignable_v<Entry>);

    std::vector<Entry> entries;
    bool direct_experts = false;
    bool preparing = false;

    BasicGraphCache() { entries.reserve(MaxEntries); }
    ~BasicGraphCache() noexcept {
        if (!entries.empty()) release_all_noexcept();
    }
    BasicGraphCache(const BasicGraphCache&) = delete;
    BasicGraphCache& operator=(const BasicGraphCache&) = delete;

    void seal() noexcept { sealed_ = true; }
    bool is_sealed() const noexcept { return sealed_; }

    template <class Fn>
    void prepare(std::size_t floor_bytes, Fn&& dispatch) {
        if (preparing) throw std::logic_error("recursive graph preparation");
        Ops::with_prepare_budget(floor_bytes, [&] {
            struct Restore {
                bool& active;
                ~Restore() noexcept { active = false; }
            } restore{preparing};
            preparing = true;
            dispatch();
        });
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
        Ops::release_and_trim(stream, [&] {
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
        Ops::release_and_trim(stream, [&] {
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

enum class GraphUse { replay, prepare };

template <GraphUse mode = GraphUse::prepare, class Key, class Payload, std::size_t MaxEntries,
          class GraphHandle, class Ops, bool EnforceStepKey, class RunFn,
          class MakePayload = std::nullptr_t>
GraphCaptureResult prepare_graph(
    BasicGraphCache<Key, Payload, MaxEntries, GraphHandle, Ops, EnforceStepKey>& cache,
    const Key& key, Stream stream, RunFn&& run_capture, MakePayload&& make_payload = nullptr,
    BasicGraphCacheEntry<Key, Payload, GraphHandle>** out_entry = nullptr) {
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

    BasicGraphCacheEntry<Key, Payload, GraphHandle>* slot = nullptr;
    BasicGraphCacheEntry<Key, Payload, GraphHandle> next{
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
            Ops::release_and_trim(stream, [&] { next.graph.destroy_handles(); });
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
            const char* capture_err = Ops::capture_unsupported_reason(error);
            if (cache.preparing || capture_err == nullptr) throw;
            next.graph.reset();
            return {GraphReplay::fallback, capture_err};
        }
    }

    cache.touch(next);
    if (slot) {
        perf::state().note("step_graph_lru_evict",
                           "step graph cache full; evicting least-recently-used graph");
        Ops::release_and_trim(stream, [&] { slot->graph.destroy_handles(); });
        *slot = std::move(next);
    } else {
        slot = &cache.entries.emplace_back(std::move(next));
    }
    if (out_entry) *out_entry = slot;
    return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class GraphHandle, class Ops,
          bool EnforceStepKey, class RunFn, class MakePayload = std::nullptr_t>
GraphCaptureResult capture_or_replay(
    BasicGraphCache<Key, Payload, MaxEntries, GraphHandle, Ops, EnforceStepKey>& cache,
    const Key& key, Stream stream, RunFn&& run_capture, MakePayload&& make_payload = nullptr,
    BasicGraphCacheEntry<Key, Payload, GraphHandle>** out_entry = nullptr) {
    if (auto* hit = cache.find(key)) {
        hit->graph.launch(stream);
        cache.touch(*hit);
        if (out_entry) *out_entry = hit;
        return {GraphReplay::hit, nullptr};
    }
    return prepare_graph<GraphUse::replay>(cache, key, stream, std::forward<RunFn>(run_capture),
                                           std::forward<MakePayload>(make_payload), out_entry);
}

template <class Key, class Payload, std::size_t MaxEntries, class GraphHandle, class Ops,
          bool EnforceStepKey, class RunFn>
GraphCaptureResult replay_or_emit(
    BasicGraphCache<Key, Payload, MaxEntries, GraphHandle, Ops, EnforceStepKey>& cache,
    const Key& key, Stream stream, perf::GraphStats& metric, const char* fallback_note_tag,
    const char* fallback_reason, RunFn&& emit_body) {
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
