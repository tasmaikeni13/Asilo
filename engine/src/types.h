#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace rith {

constexpr int FILES = 8;
constexpr int RANKS = 16;
constexpr int NUM_SQUARES = 128;
constexpr int NUM_PIECES = 48;
constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 640;
constexpr int MAX_CAPTURES_PER_MOVE = 24;
constexpr int MAX_NO_CAPTURE_PLIES = 100;

constexpr int WIN_SCORE = 30000;
constexpr int WIN_BOUND = WIN_SCORE - 256;
constexpr int INF_SCORE = 32000;
constexpr int NO_SCORE = 32001;

enum Color : int { WHITE = 0, BLACK = 1 };

enum Shape : int {
    SHAPE_CIRCLE = 0,
    SHAPE_TRIANGLE = 1,
    SHAPE_SQUARE = 2,
    SHAPE_PYRAMID = 3
};

enum Action : uint32_t {
    ACT_MOVE = 0,
    ACT_FLY = 1,
    ACT_CAPTURE = 2
};

enum CapKind : uint32_t {
    CAP_NONE = 0,
    CAP_MEETING = 1,
    CAP_ASSAULT = 2,
    CAP_ERUPTION = 3,
    CAP_AMBUSCADE = 4,
    CAP_SIEGE = 5
};

enum OutcomeStatus : uint8_t {
    STATUS_ONGOING = 0,
    STATUS_WIN = 1,
    STATUS_DRAW = 2
};

constexpr int make_sq(int f, int r) noexcept { return (r << 3) | f; }
constexpr int sq_file(int sq) noexcept { return sq & 7; }
constexpr int sq_rank(int sq) noexcept { return sq >> 3; }
constexpr bool is_enemy_half(int color, int sq) noexcept {
    return color == WHITE ? (sq >= 64) : (sq < 64);
}
constexpr int other_color(int c) noexcept { return c ^ 1; }

inline std::string sq_to_str(int sq) {
    std::string s;
    s.push_back(static_cast<char>('a' + sq_file(sq)));
    s += std::to_string(sq_rank(sq) + 1);
    return s;
}

inline int parse_sq(const std::string& s) {
    if (s.size() < 2 || s.size() > 3) return -1;
    char fc = s[0];
    if (fc >= 'A' && fc <= 'Z') fc = static_cast<char>(fc - 'A' + 'a');
    if (fc < 'a' || fc >= 'a' + FILES) return -1;
    if (s[1] == '0') return -1;
    int f = fc - 'a';
    int r_val = 0;
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return -1;
        r_val = r_val * 10 + (s[i] - '0');
    }
    int r = r_val - 1;
    if (r < 0 || r >= RANKS) return -1;
    return make_sq(f, r);
}

constexpr int count_digits(int n) noexcept {
    if (n >= 100) return 3;
    if (n >= 10) return 2;
    return 1;
}

constexpr uint64_t splitmix64_step(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// 32-bit packed Move:
// bits  0..6 : from_sq (0..127; ignored/-1 sentinel when CAPTURE+SIEGE)
// bits  7..13: to_sq   (0..127)
// bits 14..15: action  (MOVE=0, FLY=1, CAPTURE=2)
// bits 16..18: cap_kind (0..5)
// bits 19..25: attacker2_sq (0..127)
// bits 26..31: layer_idx (0=whole/non-pyramid, 1..6 = pyramid layer index + 1)
struct Move {
    uint32_t raw = 0;

    constexpr Move() noexcept = default;
    constexpr explicit Move(uint32_t v) noexcept : raw(v) {}

    static constexpr Move make_move(int from, int to) noexcept {
        return Move(static_cast<uint32_t>(from & 0x7F)
                  | (static_cast<uint32_t>(to & 0x7F) << 7)
                  | (ACT_MOVE << 14));
    }
    static constexpr Move make_fly(int from, int to) noexcept {
        return Move(static_cast<uint32_t>(from & 0x7F)
                  | (static_cast<uint32_t>(to & 0x7F) << 7)
                  | (ACT_FLY << 14));
    }
    static constexpr Move make_capture(int from, int to, CapKind kind, int att2 = 0, int layer_plus1 = 0) noexcept {
        return Move(static_cast<uint32_t>((from < 0 ? 127 : from) & 0x7F)
                  | (static_cast<uint32_t>(to & 0x7F) << 7)
                  | (ACT_CAPTURE << 14)
                  | (static_cast<uint32_t>(kind) << 16)
                  | (static_cast<uint32_t>((att2 < 0 ? 127 : att2) & 0x7F) << 19)
                  | (static_cast<uint32_t>(layer_plus1 & 0x3F) << 26));
    }

    constexpr bool is_none() const noexcept { return raw == 0; }
    constexpr explicit operator bool() const noexcept { return raw != 0; }
    constexpr bool operator==(Move o) const noexcept { return raw == o.raw; }
    constexpr bool operator!=(Move o) const noexcept { return raw != o.raw; }

    constexpr Action action() const noexcept { return static_cast<Action>((raw >> 14) & 3); }
    constexpr CapKind cap_kind() const noexcept { return static_cast<CapKind>((raw >> 16) & 7); }
    constexpr int from_sq() const noexcept {
        return (action() == ACT_CAPTURE && cap_kind() == CAP_SIEGE) ? -1 : static_cast<int>(raw & 0x7F);
    }
    constexpr int to_sq() const noexcept { return static_cast<int>((raw >> 7) & 0x7F); }
    constexpr int attacker2_sq() const noexcept {
        return (action() == ACT_CAPTURE && cap_kind() == CAP_AMBUSCADE)
            ? static_cast<int>((raw >> 19) & 0x7F) : -1;
    }
    constexpr int layer_idx_plus1() const noexcept { return static_cast<int>((raw >> 26) & 0x3F); }
};

constexpr Move MOVE_NONE = Move(0);

inline int popcnt64(uint64_t x) noexcept {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

inline int lsb64(uint64_t x) noexcept {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

inline int msb64(uint64_t x) noexcept {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanReverse64(&idx, x);
    return static_cast<int>(idx);
#else
    return 63 - __builtin_clzll(x);
#endif
}

// 128-bit bitboard tailored to the 8x16 Rithmomachia board:
// lo = ranks 1..8 (White's half, sq 0..63)
// hi = ranks 9..16 (Black's half, sq 64..127)
struct Bitboard {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr Bitboard() noexcept = default;
    constexpr Bitboard(uint64_t l, uint64_t h) noexcept : lo(l), hi(h) {}

    static constexpr Bitboard from_sq(int sq) noexcept {
        return (sq < 64) ? Bitboard(1ULL << sq, 0) : Bitboard(0, 1ULL << (sq - 64));
    }

    constexpr bool empty() const noexcept { return (lo | hi) == 0; }
    constexpr bool any() const noexcept { return (lo | hi) != 0; }
    constexpr explicit operator bool() const noexcept { return any(); }

    constexpr bool test(int sq) const noexcept {
        return (sq < 64) ? ((lo >> sq) & 1ULL) != 0 : ((hi >> (sq - 64)) & 1ULL) != 0;
    }
    constexpr void set(int sq) noexcept {
        if (sq < 64) lo |= (1ULL << sq);
        else hi |= (1ULL << (sq - 64));
    }
    constexpr void clear(int sq) noexcept {
        if (sq < 64) lo &= ~(1ULL << sq);
        else hi &= ~(1ULL << (sq - 64));
    }
    constexpr void toggle(int sq) noexcept {
        if (sq < 64) lo ^= (1ULL << sq);
        else hi ^= (1ULL << (sq - 64));
    }

    constexpr Bitboard operator|(Bitboard o) const noexcept { return Bitboard(lo | o.lo, hi | o.hi); }
    constexpr Bitboard operator&(Bitboard o) const noexcept { return Bitboard(lo & o.lo, hi & o.hi); }
    constexpr Bitboard operator^(Bitboard o) const noexcept { return Bitboard(lo ^ o.lo, hi ^ o.hi); }
    constexpr Bitboard operator~() const noexcept { return Bitboard(~lo, ~hi); }
    constexpr Bitboard& operator|=(Bitboard o) noexcept { lo |= o.lo; hi |= o.hi; return *this; }
    constexpr Bitboard& operator&=(Bitboard o) noexcept { lo &= o.lo; hi &= o.hi; return *this; }
    constexpr Bitboard& operator^=(Bitboard o) noexcept { lo ^= o.lo; hi ^= o.hi; return *this; }
    constexpr bool operator==(Bitboard o) const noexcept { return lo == o.lo && hi == o.hi; }
    constexpr bool operator!=(Bitboard o) const noexcept { return lo != o.lo || hi != o.hi; }

    inline int popcount() const noexcept { return popcnt64(lo) + popcnt64(hi); }
    inline int lsb() const noexcept { return lo ? lsb64(lo) : (64 + lsb64(hi)); }
    inline int msb() const noexcept { return hi ? (64 + msb64(hi)) : msb64(lo); }
    inline int pop_lsb() noexcept {
        if (lo) {
            int s = lsb64(lo);
            lo &= lo - 1;
            return s;
        }
        int s = 64 + lsb64(hi);
        hi &= hi - 1;
        return s;
    }
};

constexpr Bitboard BB_EMPTY = Bitboard(0, 0);
constexpr Bitboard BB_WHITE_HALF = Bitboard(~0ULL, 0);
constexpr Bitboard BB_BLACK_HALF = Bitboard(0, ~0ULL);

struct Outcome {
    OutcomeStatus status = STATUS_ONGOING;
    int8_t winner = -1; // WHITE / BLACK / -1
    uint8_t category = 0; // 0=none, 1=proper, 2=common, 3=stalemate, 4=draw
    uint8_t tier = 0;     // proper: 1=Magna,2=Major,3=Excell; common: 1=Corpore,2=Bonis; draw: 1=Rep,2=Clock
    uint8_t prog_mask = 0; // bit0=AP, bit1=GP, bit2=HP
    int8_t win_sq[4] = {-1, -1, -1, -1};
    uint8_t win_count = 0;
};

} // namespace rith
