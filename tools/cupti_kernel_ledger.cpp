#include <cupti.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

#ifndef SEPPIA_CUPTI_KERNEL_RECORD
#if defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130400
#define SEPPIA_CUPTI_KERNEL_RECORD CUpti_ActivityKernel13
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130000
#define SEPPIA_CUPTI_KERNEL_RECORD CUpti_ActivityKernel10
#else
#define SEPPIA_CUPTI_KERNEL_RECORD CUpti_ActivityKernel9
#endif
#endif

namespace {

constexpr std::size_t k_buffer_bytes = std::size_t{256} << 10;
constexpr std::size_t k_buffer_align = 8;

struct LedgerState {
    std::mutex mu;
    std::unordered_map<std::string, uint64_t> counts;
    bool initialized = false;
    bool flushed = false;
};

LedgerState& ledger_state() noexcept {
    static LedgerState* s = new LedgerState();
    return *s;
}

std::string escape_json(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '"') {
            out += "\\\"";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

void CUPTIAPI on_buffer_requested(uint8_t** buffer, std::size_t* size,
                                  std::size_t* max_num_records) {
    void* mem = nullptr;
    if (posix_memalign(&mem, k_buffer_align, k_buffer_bytes) != 0) {
        *buffer = nullptr;
        *size = 0;
        *max_num_records = 0;
        return;
    }
    *buffer = static_cast<uint8_t*>(mem);
    *size = k_buffer_bytes;
    *max_num_records = 0;
}

void CUPTIAPI on_buffer_completed(CUcontext /*ctx*/, uint32_t /*stream_id*/, uint8_t* buffer,
                                  std::size_t /*size*/, std::size_t valid_size) {
    if (buffer == nullptr) return;
    CUpti_Activity* record = nullptr;
    std::vector<std::string> batch;
    while (cuptiActivityGetNextRecord(buffer, valid_size, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
            record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            const auto* k = reinterpret_cast<const SEPPIA_CUPTI_KERNEL_RECORD*>(record);
            if (k->name != nullptr && k->name[0] != '\0') {
                batch.emplace_back(k->name);
            }
        }
    }
    std::free(buffer);
    if (batch.empty()) return;
    auto& st = ledger_state();
    std::lock_guard<std::mutex> lock(st.mu);
    for (const std::string& name : batch) {
        ++st.counts[name];
    }
}

void flush_ledger() noexcept {
    auto& st = ledger_state();
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.initialized || st.flushed) return;
        st.flushed = true;
    }
    (void)cuptiActivityFlushAll(0);

    const char* raw_dir = std::getenv("SEPPIA_CUPTI_LEDGER_DIR");
    if (raw_dir == nullptr || raw_dir[0] == '\0') {
        raw_dir = std::getenv("SEPPIA_MATRIX_LEDGER_DIR");
    }
    if (raw_dir == nullptr || raw_dir[0] == '\0') return;

    std::vector<std::pair<std::string, uint64_t>> rows;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        rows.reserve(st.counts.size());
        for (const auto& [k, v] : st.counts) rows.emplace_back(k, v);
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    try {
        std::filesystem::path dir(raw_dir);
        std::filesystem::create_directories(dir);
        const std::filesystem::path out_path =
            dir / ("cupti." + std::to_string(static_cast<long long>(::getpid())) + ".jsonl");
        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (!out.good()) return;
        for (const auto& [name, count] : rows) {
            out << "{\"kernel\":\"" << escape_json(name) << "\",\"launches\":" << count << "}\n";
        }
        out.flush();
    } catch (...) {
    }
}

}  // namespace

extern "C" int InitializeInjection(void) {
    auto& st = ledger_state();
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.initialized) return 1;
        st.initialized = true;
    }
    if (cuptiActivityRegisterCallbacks(on_buffer_requested, on_buffer_completed) != CUPTI_SUCCESS) {
        return 0;
    }
    if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) {
        return 0;
    }
    std::atexit(flush_ledger);
    return 1;
}
