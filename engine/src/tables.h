#pragma once

#include "types.h"

namespace rith {

struct PieceSpec {
    uint8_t id;
    uint8_t color;
    uint8_t shape;
    uint16_t value; // Face value for regular; base initial sum for Pyramid
    uint8_t init_sq;
    uint8_t full_mask; // Pyramid full layer mask, else 0
};

struct PyramidLayer {
    uint16_t value;
    uint8_t shape;
};

constexpr int WHITE_PYR_LAYERS = 6;
constexpr int BLACK_PYR_LAYERS = 5;

extern const PieceSpec PIECE_SPECS[NUM_PIECES];
extern const PyramidLayer PYR_LAYERS[2][6];
extern const uint8_t PYR_LAYER_COUNT[2];

// Fast lookup tables indexed by pyramid layer mask (0..63)
extern uint16_t PYR_TOTAL[2][64];
extern uint8_t PYR_SHAPE_MASK[2][64]; // bit0=C, bit1=T, bit2=S
extern uint8_t PYR_POPCNT[64];

// Zobrist keys matching Phase 2 Python bit-for-bit
extern uint64_t ZOBRIST_SQ_KEYS[NUM_SQUARES][64];
extern uint64_t ZOBRIST_SIDE_KEY;

// Precomputed triad completion table for eval:
// For any pair of distinct piece values in [0..361], compact AP/GP/HP third-value candidates
struct ThirdCandidates {
    uint16_t vals[4];
    uint8_t count;
};
extern uint16_t PIECE_VAL_SET_MASK[2][362]; // nonzero if color owns a piece with that exact value in init set

void init_tables();

inline uint64_t piece_zobrist(int sq, int pid, uint8_t pyr_mask) noexcept {
    uint64_t k = ZOBRIST_SQ_KEYS[sq][pid];
    if (PIECE_SPECS[pid].shape == SHAPE_PYRAMID) {
        k ^= splitmix64_step((static_cast<uint64_t>(pyr_mask) << 8) | static_cast<uint64_t>(pid));
    }
    return k;
}

inline int triad_prog_mask(int a, int b, int c) noexcept {
    // Assumes strictly ascending a < b < c
    int m = 0;
    if (2 * b == a + c) m |= 1;                    // Arithmetic
    if (b * b == a * c) m |= 2;                    // Geometric
    if (b * (a + c) == 2 * a * c) m |= 4;          // Harmonic
    return m;
}

} // namespace rith
