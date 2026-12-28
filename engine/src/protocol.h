#pragma once

#include "search.h"

#include <cctype>
#include <cstdint>
#include <limits>
#include <string>

namespace rith {

constexpr int MAX_PERFT_DEPTH = 256;

// Strict base-10 integer parsers (reject empty, leading/trailing whitespace or garbage, overflow)
inline bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    unsigned char c0 = static_cast<unsigned char>(s[0]);
    if (!std::isdigit(c0) && s[0] != '-') return false;
    if (s[0] == '-' && s.size() == 1) return false;
    try {
        size_t idx = 0;
        long long v = std::stoll(s, &idx, 10);
        if (idx != s.size()) return false;
        out = static_cast<int64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool parse_int_strict(const std::string& s, int& out) {
    int64_t v = 0;
    if (!parse_i64_strict(s, v)) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

// Run protocol loop over stdin/stdout (supports initial_cfg from CLI flags)
void run_protocol(const SearchConfig& initial_cfg = SearchConfig::preset_full(),
                  const std::string& initial_eval_file = "");

// Benchmark suite across 6 diverse positions
void run_bench(const SearchConfig& cfg, int depth, const std::string& eval_file = "");

// Perft runner from given position
uint64_t perft(Position& pos, int depth, StateInfo* pool);

} // namespace rith
