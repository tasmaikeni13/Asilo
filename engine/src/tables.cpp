#include "tables.h"

#include <cstring>

namespace rith {

const PyramidLayer PYR_LAYERS[2][6] = {
    {
        {1, SHAPE_CIRCLE}, {4, SHAPE_CIRCLE}, {9, SHAPE_TRIANGLE},
        {16, SHAPE_TRIANGLE}, {25, SHAPE_SQUARE}, {36, SHAPE_SQUARE}
    },
    {
        {16, SHAPE_CIRCLE}, {25, SHAPE_TRIANGLE}, {36, SHAPE_TRIANGLE},
        {49, SHAPE_SQUARE}, {64, SHAPE_SQUARE}, {0, 0}
    }
};

const uint8_t PYR_LAYER_COUNT[2] = {WHITE_PYR_LAYERS, BLACK_PYR_LAYERS};

// Exact piece IDs 0..47 matching game/rithmomachia_core.py _build_initial_pieces()
const PieceSpec PIECE_SPECS[NUM_PIECES] = {
    // White (0..23)
    { 0, WHITE, SHAPE_CIRCLE,   2,   make_sq(2, 3), 0},
    { 1, WHITE, SHAPE_CIRCLE,   4,   make_sq(3, 3), 0},
    { 2, WHITE, SHAPE_CIRCLE,   6,   make_sq(4, 3), 0},
    { 3, WHITE, SHAPE_CIRCLE,   8,   make_sq(5, 3), 0},
    { 4, WHITE, SHAPE_TRIANGLE, 72,  make_sq(0, 2), 0},
    { 5, WHITE, SHAPE_TRIANGLE, 42,  make_sq(1, 2), 0},
    { 6, WHITE, SHAPE_CIRCLE,   4,   make_sq(2, 2), 0},
    { 7, WHITE, SHAPE_CIRCLE,   16,  make_sq(3, 2), 0},
    { 8, WHITE, SHAPE_CIRCLE,   36,  make_sq(4, 2), 0},
    { 9, WHITE, SHAPE_CIRCLE,   64,  make_sq(5, 2), 0},
    {10, WHITE, SHAPE_TRIANGLE, 20,  make_sq(6, 2), 0},
    {11, WHITE, SHAPE_TRIANGLE, 6,   make_sq(7, 2), 0},
    {12, WHITE, SHAPE_SQUARE,   153, make_sq(0, 1), 0},
    {13, WHITE, SHAPE_PYRAMID,  91,  make_sq(1, 1), 0x3F},
    {14, WHITE, SHAPE_TRIANGLE, 81,  make_sq(2, 1), 0},
    {15, WHITE, SHAPE_TRIANGLE, 49,  make_sq(3, 1), 0},
    {16, WHITE, SHAPE_TRIANGLE, 25,  make_sq(4, 1), 0},
    {17, WHITE, SHAPE_TRIANGLE, 9,   make_sq(5, 1), 0},
    {18, WHITE, SHAPE_SQUARE,   45,  make_sq(6, 1), 0},
    {19, WHITE, SHAPE_SQUARE,   15,  make_sq(7, 1), 0},
    {20, WHITE, SHAPE_SQUARE,   289, make_sq(0, 0), 0},
    {21, WHITE, SHAPE_SQUARE,   169, make_sq(1, 0), 0},
    {22, WHITE, SHAPE_SQUARE,   81,  make_sq(6, 0), 0},
    {23, WHITE, SHAPE_SQUARE,   25,  make_sq(7, 0), 0},
    // Black (24..47)
    {24, BLACK, SHAPE_CIRCLE,   9,   make_sq(2, 12), 0},
    {25, BLACK, SHAPE_CIRCLE,   7,   make_sq(3, 12), 0},
    {26, BLACK, SHAPE_CIRCLE,   5,   make_sq(4, 12), 0},
    {27, BLACK, SHAPE_CIRCLE,   3,   make_sq(5, 12), 0},
    {28, BLACK, SHAPE_TRIANGLE, 12,  make_sq(0, 13), 0},
    {29, BLACK, SHAPE_TRIANGLE, 30,  make_sq(1, 13), 0},
    {30, BLACK, SHAPE_CIRCLE,   81,  make_sq(2, 13), 0},
    {31, BLACK, SHAPE_CIRCLE,   49,  make_sq(3, 13), 0},
    {32, BLACK, SHAPE_CIRCLE,   25,  make_sq(4, 13), 0},
    {33, BLACK, SHAPE_CIRCLE,   9,   make_sq(5, 13), 0},
    {34, BLACK, SHAPE_TRIANGLE, 56,  make_sq(6, 13), 0},
    {35, BLACK, SHAPE_TRIANGLE, 90,  make_sq(7, 13), 0},
    {36, BLACK, SHAPE_SQUARE,   28,  make_sq(0, 14), 0},
    {37, BLACK, SHAPE_SQUARE,   66,  make_sq(1, 14), 0},
    {38, BLACK, SHAPE_TRIANGLE, 16,  make_sq(2, 14), 0},
    {39, BLACK, SHAPE_TRIANGLE, 36,  make_sq(3, 14), 0},
    {40, BLACK, SHAPE_TRIANGLE, 64,  make_sq(4, 14), 0},
    {41, BLACK, SHAPE_TRIANGLE, 100, make_sq(5, 14), 0},
    {42, BLACK, SHAPE_SQUARE,   120, make_sq(6, 14), 0},
    {43, BLACK, SHAPE_PYRAMID,  190, make_sq(7, 14), 0x1F},
    {44, BLACK, SHAPE_SQUARE,   49,  make_sq(0, 15), 0},
    {45, BLACK, SHAPE_SQUARE,   121, make_sq(1, 15), 0},
    {46, BLACK, SHAPE_SQUARE,   225, make_sq(6, 15), 0},
    {47, BLACK, SHAPE_SQUARE,   361, make_sq(7, 15), 0},
};

uint16_t PYR_TOTAL[2][64];
uint8_t PYR_SHAPE_MASK[2][64];
uint8_t PYR_POPCNT[64];

uint64_t ZOBRIST_SQ_KEYS[NUM_SQUARES][64];
uint64_t ZOBRIST_SIDE_KEY;

uint16_t PIECE_VAL_SET_MASK[2][362];

void init_tables() {
    for (int m = 0; m < 64; ++m) {
        PYR_POPCNT[m] = static_cast<uint8_t>(popcnt64(static_cast<uint64_t>(m)));
        for (int c = 0; c < 2; ++c) {
            uint16_t tot = 0;
            uint8_t sm = 0;
            for (int i = 0; i < PYR_LAYER_COUNT[c]; ++i) {
                if ((m >> i) & 1) {
                    tot += PYR_LAYERS[c][i].value;
                    sm |= static_cast<uint8_t>(1u << PYR_LAYERS[c][i].shape);
                }
            }
            PYR_TOTAL[c][m] = tot;
            PYR_SHAPE_MASK[c][m] = sm;
        }
    }

    // Exact same Zobrist seed & loop order as game/rithmomachia_core.py
    uint64_t seed = 0x524954484D4F4D41ULL;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        for (int slot = 0; slot < 64; ++slot) {
            seed = splitmix64_step(seed);
            ZOBRIST_SQ_KEYS[sq][slot] = seed;
        }
    }
    seed = splitmix64_step(seed);
    ZOBRIST_SIDE_KEY = seed;

    std::memset(PIECE_VAL_SET_MASK, 0, sizeof(PIECE_VAL_SET_MASK));
    for (int i = 0; i < NUM_PIECES; ++i) {
        const auto& ps = PIECE_SPECS[i];
        if (ps.value < 362) PIECE_VAL_SET_MASK[ps.color][ps.value] = 1;
    }
}

} // namespace rith
