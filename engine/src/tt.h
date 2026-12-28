#pragma once

#include "types.h"

#include <atomic>

namespace rith {

enum TTFlag : uint8_t {
    TT_NONE = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

// Decoded snapshot returned by probe()
struct TTEntry {
    Move best_move{};
    int16_t score = 0;
    int16_t eval = NO_SCORE;
    int8_t depth = 0;
    uint8_t flag = TT_NONE;
    uint8_t gen = 0;
};

// Lockless XOR-keyed 16-byte atomic entry for safe Lazy SMP under C++20:
//   w1 = [bits 0..31: best_move] | [32..47: score(i16)] | [48..63: eval(i16)]
//   w0 = ([bits 0..47: tag48] | [48..55: depth(i8)] | [56..57: flag(2)] | [58..63: gen(6)]) ^ w1
// Any torn read across w0/w1 corrupts tag48 with probability 1 - 2^-48.
struct TTSlot {
    std::atomic<uint64_t> w0;
    std::atomic<uint64_t> w1;
};
static_assert(sizeof(TTSlot) == 16, "TTSlot must be 16 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "atomic<uint64_t> must be lock-free");

struct TTCluster {
    TTSlot entries[4]; // exact 64-byte CPU cache line
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");

class TranspositionTable {
public:
    TranspositionTable() = default;
    ~TranspositionTable();

    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize_mb(size_t mb);
    void clear();
    void new_search() noexcept {
        generation_.store(static_cast<uint8_t>((generation_.load(std::memory_order_relaxed) + 1) & 0x3F),
                          std::memory_order_relaxed);
    }

    inline void prefetch(uint64_t hash) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (table_) __builtin_prefetch(&table_[hash & mask_], 0, 1);
#elif defined(_MSC_VER)
        if (table_) _mm_prefetch(reinterpret_cast<const char*>(&table_[hash & mask_]), _MM_HINT_T1);
#endif
    }

    bool probe(uint64_t hash, TTEntry& out) const noexcept;
    void store(uint64_t hash, Move move, int score, int eval, int depth, TTFlag flag) noexcept;
    int hashfull() const noexcept;

private:
    TTCluster* table_ = nullptr;
    size_t mask_ = 0;
    size_t count_ = 0;
    std::atomic<uint8_t> generation_{0};
};

inline int score_to_tt(int score, int ply) noexcept {
    if (score >= WIN_BOUND) return score + ply;
    if (score <= -WIN_BOUND) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) noexcept {
    if (score >= WIN_BOUND) return score - ply;
    if (score <= -WIN_BOUND) return score + ply;
    return score;
}

} // namespace rith
