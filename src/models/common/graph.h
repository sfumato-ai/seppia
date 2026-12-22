#pragma once

#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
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

inline bool is_capture_exception(const std::exception& e) noexcept {
    const char* msg = e.what();
    return msg &&
           (std::strstr(msg, "Capture") != nullptr || std::strstr(msg, "capture") != nullptr);
}

struct CaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit CaptureGuard(cudaStream_t s) noexcept : stream(s), active(true) {}
    ~CaptureGuard() noexcept {
        if (!active) return;
        cudaGraph_t discarded = nullptr;
        (void)cudaStreamEndCapture(stream, &discarded);
        if (discarded) cudaGraphDestroy(discarded);
        (void)cudaGetLastError();
    }
    CaptureGuard(const CaptureGuard&) = delete;
    CaptureGuard& operator=(const CaptureGuard&) = delete;
    void disarm() noexcept { active = false; }
};

struct GraphHandle {
    cudaGraph_t graph = nullptr;
    GraphHandle() = default;
    ~GraphHandle() noexcept {
        if (graph) cudaGraphDestroy(graph);
    }
    GraphHandle(const GraphHandle&) = delete;
    GraphHandle& operator=(const GraphHandle&) = delete;
};

struct GraphExecHandle {
    cudaGraphExec_t exec = nullptr;
    GraphExecHandle() = default;
    ~GraphExecHandle() noexcept {
        if (exec) cudaGraphExecDestroy(exec);
    }
    GraphExecHandle(const GraphExecHandle&) = delete;
    GraphExecHandle& operator=(const GraphExecHandle&) = delete;
    cudaGraphExec_t release() noexcept { return std::exchange(exec, nullptr); }
};

}

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
    Key key{};
    cudaGraphExec_t exec = nullptr;
    Payload payload{};
    std::uint64_t last_use = 0;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
struct GraphCache {
    std::vector<GraphCacheEntry<Key, Payload>> entries;
    std::uint64_t clock = 0;

    GraphCache() = default;
    ~GraphCache() noexcept { clear(); }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    bool contains(const Key& key) const {
        return std::any_of(entries.begin(), entries.end(),
                           [&](const auto& e) { return e.key == key; });
    }

    GraphCacheEntry<Key, Payload>* find(const Key& key) {
        for (auto& entry : entries) {
            if (entry.key == key) {
                entry.last_use = ++clock;
                return &entry;
            }
        }
        return nullptr;
    }

    GraphCacheEntry<Key, Payload>& insert(const Key& key, cudaGraphExec_t exec,
                                          Payload payload = {}, Stream stream = nullptr) {
        if (entries.size() >= MaxEntries) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const auto& a, const auto& b) {
                                               return a.last_use < b.last_use;
                                           });
            if (victim->exec) {
                if (stream != nullptr) cuda::sync_setup(stream);
                cudaGraphExecDestroy(victim->exec);
            }
            entries.erase(victim);
        }
        entries.push_back(GraphCacheEntry<Key, Payload>{key, exec, std::move(payload), ++clock});
        return entries.back();
    }

    void clear(Stream stream = nullptr) noexcept {
        if (entries.empty()) return;
        if (stream != nullptr) {
            cuda::drain_teardown(stream);
        }
        for (auto& entry : entries) {
            if (entry.exec) {
                cudaGraphExecDestroy(entry.exec);
                entry.exec = nullptr;
            }
        }
        entries.clear();
        cuda::trim_graph_mem_pool();
    }

    template <class Pred>
    std::size_t evict_where(Pred&& pred, Stream stream = nullptr) noexcept {
        std::size_t evicted = 0;
        bool synced = false;
        for (auto it = entries.begin(); it != entries.end();) {
            if (pred(it->key)) {
                if (!synced && stream != nullptr) {
                    cuda::drain_teardown(stream);
                    synced = true;
                }
                if (it->exec) {
                    cudaGraphExecDestroy(it->exec);
                    it->exec = nullptr;
                }
                it = entries.erase(it);
                ++evicted;
            } else {
                ++it;
            }
        }
        if (evicted > 0) cuda::trim_graph_mem_pool();
        return evicted;
    }
};

namespace detail {

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayloadFn>
GraphCaptureResult capture_into_cache(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                      cudaStream_t stream, RunFn&& run_capture,
                                      MakePayloadFn&& make_payload, bool launch_after_capture,
                                      GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (auto* hit = cache.find(key)) {
        if (launch_after_capture) CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
        if (out_entry) *out_entry = hit;
        return {GraphReplay::hit, nullptr};
    }
    const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (begin_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {GraphReplay::fallback, cudaGetErrorName(begin_err)};
    }

    GraphHandle captured;
    cudaError_t end_err = cudaSuccess;
    {
        CaptureGuard cap_guard(stream);
        try {
            run_capture();
        } catch (const std::exception& exc) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
            if (cap_status != cudaStreamCaptureStatusInvalidated &&
                !is_capture_exception(exc)) {
                throw;
            }
            cap_guard.disarm();
            cudaGraph_t discarded = nullptr;
            end_err = cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
            (void)cudaGetLastError();
            return {GraphReplay::fallback,
                    end_err != cudaSuccess ? cudaGetErrorName(end_err) : "capture_error"};
        }
        cap_guard.disarm();
        end_err = cudaStreamEndCapture(stream, &captured.graph);
    }
    if (end_err != cudaSuccess || captured.graph == nullptr) {
        (void)cudaGetLastError();
        return {GraphReplay::fallback, cudaGetErrorName(end_err)};
    }

    GraphExecHandle exec_guard;
    const cudaError_t inst_err =
        cuda::instantiate_graph_with_priority(&exec_guard.exec, captured.graph);
    if (inst_err != cudaSuccess || exec_guard.exec == nullptr) {
        (void)cudaGetLastError();
        return {GraphReplay::fallback, cudaGetErrorName(inst_err)};
    }

    if (!launch_after_capture) {
        const cudaError_t upload_err = cudaGraphUpload(exec_guard.exec, stream);
        if (upload_err != cudaSuccess) {
            (void)cudaGetLastError();
            return {GraphReplay::fallback, cudaGetErrorName(upload_err)};
        }
    }

    auto& inserted = cache.insert(key, exec_guard.exec, make_payload(), stream);
    const cudaGraphExec_t exec = exec_guard.release();
    if (launch_after_capture) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    if (out_entry) *out_entry = &inserted;
    return {GraphReplay::captured, nullptr};
}

}  // namespace detail

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayloadFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     cudaStream_t stream, RunFn&& run_capture,
                                     MakePayloadFn&& make_payload,
                                     GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    return detail::capture_into_cache(cache, key, stream, std::forward<RunFn>(run_capture),
                                      std::forward<MakePayloadFn>(make_payload), true, out_entry);
}

template <class Key, class Payload, std::size_t MaxEntries, class RunFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     cudaStream_t stream, RunFn&& run_capture) {
    return capture_or_replay(cache, key, stream, std::forward<RunFn>(run_capture),
                             [] { return Payload{}; });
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

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayloadFn>
GraphCaptureResult capture_only(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                cudaStream_t stream, RunFn&& run_capture,
                                MakePayloadFn&& make_payload,
                                GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    return detail::capture_into_cache(cache, key, stream, std::forward<RunFn>(run_capture),
                                      std::forward<MakePayloadFn>(make_payload), false, out_entry);
}

template <class Key, class Payload, std::size_t MaxEntries, class RunFn>
GraphCaptureResult capture_only(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                cudaStream_t stream, RunFn&& run_capture) {
    return capture_only(cache, key, stream, std::forward<RunFn>(run_capture),
                        [] { return Payload{}; });
}

}
