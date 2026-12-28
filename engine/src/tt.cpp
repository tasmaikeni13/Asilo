#include "tt.h"

#include <cstdlib>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace rith {

static constexpr uint64_t TAG48_MASK = (1ULL << 48) - 1ULL;

static inline uint64_t pack_w1(Move move, int16_t score, int16_t eval) noexcept {
    return static_cast<uint64_t>(move.raw)
         | (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 32)
         | (static_cast<uint64_t>(static_cast<uint16_t>(eval)) << 48);
}

static inline uint64_t pack_raw0(uint64_t tag48, int8_t depth, uint8_t flag, uint8_t gen) noexcept {
    return (tag48 & TAG48_MASK)
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48)
         | (static_cast<uint64_t>(flag & 3u) << 56)
         | (static_cast<uint64_t>(gen & 0x3Fu) << 58);
}

static inline void unpack_entry(uint64_t raw0, uint64_t d1, TTEntry& out) noexcept {
    out.best_move = Move(static_cast<uint32_t>(d1 & 0xFFFFFFFFULL));
    out.score = static_cast<int16_t>(static_cast<uint16_t>((d1 >> 32) & 0xFFFFULL));
    out.eval = static_cast<int16_t>(static_cast<uint16_t>((d1 >> 48) & 0xFFFFULL));
    out.depth = static_cast<int8_t>(static_cast<uint8_t>((raw0 >> 48) & 0xFFULL));
    out.flag = static_cast<uint8_t>((raw0 >> 56) & 3u);
    out.gen = static_cast<uint8_t>((raw0 >> 58) & 0x3Fu);
}

static inline int16_t clamp_i16(int v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32767) return -32767;
    return static_cast<int16_t>(v);
}

static inline int8_t clamp_i8(int v) noexcept {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return static_cast<int8_t>(v);
}

TranspositionTable::~TranspositionTable() {
    if (table_) {
#ifdef _WIN32
        _aligned_free(table_);
#else
        std::free(table_);
#endif
        table_ = nullptr;
    }
}

void TranspositionTable::resize_mb(size_t mb) {
    if (table_) {
#ifdef _WIN32
        _aligned_free(table_);
#else
        std::free(table_);
#endif
        table_ = nullptr;
    }
    if (mb < 1) mb = 1;
    constexpr size_t MAX_TT_MB = 4096;
    if (mb > MAX_TT_MB) mb = MAX_TT_MB;
    size_t bytes = mb * (1024ULL * 1024ULL);
    size_t num_clusters = bytes / sizeof(TTCluster);
    if (num_clusters == 0) {
        count_ = 0;
        mask_ = 0;
        generation_.store(0, std::memory_order_relaxed);
        return;
    }
    size_t pow2 = 1;
    while (pow2 <= (num_clusters >> 1)) pow2 <<= 1;
    count_ = pow2;
    mask_ = pow2 - 1;
    size_t alloc_bytes = count_ * sizeof(TTCluster);
#ifdef _WIN32
    table_ = static_cast<TTCluster*>(_aligned_malloc(alloc_bytes, 64));
#else
    table_ = static_cast<TTCluster*>(std::aligned_alloc(64, alloc_bytes));
#endif
    if (!table_) {
        count_ = 0;
        mask_ = 0;
        generation_.store(0, std::memory_order_relaxed);
        return;
    }
    clear();
}

void TranspositionTable::clear() {
    if (table_) {
        for (size_t i = 0; i < count_; ++i) {
            for (int j = 0; j < 4; ++j) {
                table_[i].entries[j].w0.store(0, std::memory_order_relaxed);
                table_[i].entries[j].w1.store(0, std::memory_order_relaxed);
            }
        }
    }
    generation_.store(0, std::memory_order_relaxed);
}

bool TranspositionTable::probe(uint64_t hash, TTEntry& out) const noexcept {
    if (!table_) return false;
    const TTCluster& cl = table_[hash & mask_];
    uint64_t tag48 = (hash >> 16) & TAG48_MASK;
    for (int i = 0; i < 4; ++i) {
        const TTSlot& s = cl.entries[i];
        uint64_t d0 = s.w0.load(std::memory_order_relaxed);
        uint64_t d1 = s.w1.load(std::memory_order_relaxed);
        uint64_t raw0 = d0 ^ d1;
        uint8_t flag = static_cast<uint8_t>((raw0 >> 56) & 3u);
        if (flag != TT_NONE && (raw0 & TAG48_MASK) == tag48) {
            unpack_entry(raw0, d1, out);
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t hash, Move move, int score, int eval, int depth, TTFlag flag) noexcept {
    if (!table_ || count_ == 0) return;
    TTCluster& cl = table_[hash & mask_];
    uint64_t tag48 = (hash >> 16) & TAG48_MASK;
    uint8_t cur_gen = generation_.load(std::memory_order_relaxed) & 0x3Fu;

    int16_t s16 = clamp_i16(score);
    int16_t e16 = clamp_i16(eval);
    int8_t d8 = clamp_i8(depth);

    TTSlot* replace = &cl.entries[0];
    int worst_val = 1000000;

    for (int i = 0; i < 4; ++i) {
        TTSlot& s = cl.entries[i];
        uint64_t d0 = s.w0.load(std::memory_order_relaxed);
        uint64_t d1 = s.w1.load(std::memory_order_relaxed);
        uint64_t raw0 = d0 ^ d1;
        uint8_t e_flag = static_cast<uint8_t>((raw0 >> 56) & 3u);
        uint64_t e_tag = raw0 & TAG48_MASK;

        if (e_flag == TT_NONE || e_tag == tag48) {
            if (e_flag != TT_NONE && e_tag == tag48) {
                int8_t e_depth = static_cast<int8_t>(static_cast<uint8_t>((raw0 >> 48) & 0xFFULL));
                Move e_move = Move(static_cast<uint32_t>(d1 & 0xFFFFFFFFULL));
                if (flag != TT_EXACT && e_flag == TT_EXACT && d8 + 2 < e_depth) {
                    if (move && !e_move) {
                        uint64_t nd1 = pack_w1(move,
                                               static_cast<int16_t>(static_cast<uint16_t>((d1 >> 32) & 0xFFFFULL)),
                                               static_cast<int16_t>(static_cast<uint16_t>((d1 >> 48) & 0xFFFFULL)));
                        s.w0.store(raw0 ^ nd1, std::memory_order_relaxed);
                        s.w1.store(nd1, std::memory_order_relaxed);
                    }
                    return;
                }
                if (move.is_none() && e_move) move = e_move;
            }
            uint64_t nd1 = pack_w1(move, s16, e16);
            uint64_t nraw0 = pack_raw0(tag48, d8, static_cast<uint8_t>(flag), cur_gen);
            s.w0.store(nraw0 ^ nd1, std::memory_order_relaxed);
            s.w1.store(nd1, std::memory_order_relaxed);
            return;
        }

        uint8_t e_gen = static_cast<uint8_t>((raw0 >> 58) & 0x3Fu);
        int8_t e_depth = static_cast<int8_t>(static_cast<uint8_t>((raw0 >> 48) & 0xFFULL));
        int age_diff = static_cast<int>((cur_gen - e_gen) & 0x3Fu);
        int quality = e_depth * 2 - age_diff * 4 + (e_flag == TT_EXACT ? 2 : 0);
        if (quality < worst_val) {
            worst_val = quality;
            replace = &s;
        }
    }

    uint64_t nd1 = pack_w1(move, s16, e16);
    uint64_t nraw0 = pack_raw0(tag48, d8, static_cast<uint8_t>(flag), cur_gen);
    replace->w0.store(nraw0 ^ nd1, std::memory_order_relaxed);
    replace->w1.store(nd1, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const noexcept {
    if (!table_ || count_ == 0) return 0;
    uint8_t cur_gen = generation_.load(std::memory_order_relaxed) & 0x3Fu;
    size_t sample = count_ < 1000 ? count_ : 1000;
    size_t used = 0;
    for (size_t i = 0; i < sample; ++i) {
        for (int j = 0; j < 4; ++j) {
            const TTSlot& s = table_[i].entries[j];
            uint64_t raw0 = s.w0.load(std::memory_order_relaxed) ^ s.w1.load(std::memory_order_relaxed);
            uint8_t flag = static_cast<uint8_t>((raw0 >> 56) & 3u);
            uint8_t gen = static_cast<uint8_t>((raw0 >> 58) & 0x3Fu);
            if (flag != TT_NONE && gen == cur_gen) ++used;
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample * 4ULL));
}

} // namespace rith
