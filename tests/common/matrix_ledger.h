#pragma once

#include "core/os.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test {

class MatrixLedger {
  public:
    explicit MatrixLedger(std::string test_name) : test_name_(std::move(test_name)) {
        const std::string raw = os::env_var("SEPPIA_MATRIX_LEDGER_DIR");
        if (!raw.empty()) {
            dir_ = os::path_from_utf8(raw);
            enabled_ = true;
        }
    }

    ~MatrixLedger() noexcept {
        try {
            flush();
        } catch (...) {
        }
    }

    MatrixLedger(const MatrixLedger&) = delete;
    MatrixLedger& operator=(const MatrixLedger&) = delete;

    bool enabled() const noexcept { return enabled_; }

    void record_positive(std::string_view axis, std::string_view item, std::string_view cell,
                         std::string_view oracle_kind, int assertions_passed = 1) {
        if (!enabled_) return;
        std::string line = "{\"assertions_passed\":";
        line += std::to_string(assertions_passed);
        line += ",\"axis\":";
        append_json_str(line, axis);
        line += ",\"cell\":";
        append_json_str(line, cell);
        line += ",\"item\":";
        append_json_str(line, item);
        line += ",\"mode\":\"positive\",\"oracle_kind\":";
        append_json_str(line, oracle_kind);
        line += "}\n";
        std::lock_guard lk(mu_);
        lines_.push_back(std::move(line));
    }

    void record_negative(std::string_view axis, std::string_view item, std::string_view cell,
                         std::string_view rejection_kind, int assertions_passed = 1) {
        if (!enabled_) return;
        std::string line = "{\"assertions_passed\":";
        line += std::to_string(assertions_passed);
        line += ",\"axis\":";
        append_json_str(line, axis);
        line += ",\"cell\":";
        append_json_str(line, cell);
        line += ",\"item\":";
        append_json_str(line, item);
        line += ",\"mode\":\"negative\",\"rejection_kind\":";
        append_json_str(line, rejection_kind);
        line += "}\n";
        std::lock_guard lk(mu_);
        lines_.push_back(std::move(line));
    }

    void flush() {
        if (!enabled_) return;
        std::vector<std::string> pending;
        {
            std::lock_guard lk(mu_);
            if (lines_.empty()) return;
            pending.swap(lines_);
        }
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        const std::string fname = test_name_ + "." + std::to_string(os::process_id()) + ".jsonl";
        const std::filesystem::path out_path = dir_ / fname;
        std::ofstream out(out_path, std::ios::binary | std::ios::app);
        if (!out.good()) {
            throw std::runtime_error("MatrixLedger: failed to open " + os::path_utf8(out_path));
        }
        for (const std::string& ln : pending) {
            out.write(ln.data(), static_cast<std::streamsize>(ln.size()));
        }
        out.flush();
        if (!out.good()) {
            throw std::runtime_error("MatrixLedger: write failed for " + os::path_utf8(out_path));
        }
    }

  private:
    static void append_json_str(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[7];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    std::string test_name_;
    std::filesystem::path dir_;
    bool enabled_ = false;
    std::mutex mu_;
    std::vector<std::string> lines_;
};

}  // namespace seppia::test
