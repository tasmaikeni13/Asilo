#pragma once

#include "types.h"

namespace rith {

extern Bitboard DIAG1_MASK[NUM_SQUARES];
extern Bitboard ORTH1_MASK[NUM_SQUARES];
extern Bitboard ORTH2_MASK[NUM_SQUARES];
extern Bitboard ORTH3_MASK[NUM_SQUARES];
extern Bitboard FLY_TRI_MASK[NUM_SQUARES];
extern Bitboard FLY_SQ_MASK[NUM_SQUARES];

// Orthogonal rays strictly away from sq
extern Bitboard NORTH_MASK[NUM_SQUARES];
extern Bitboard SOUTH_MASK[NUM_SQUARES];
extern Bitboard EAST_MASK[NUM_SQUARES];
extern Bitboard WEST_MASK[NUM_SQUARES];

// Intermediate squares between from_sq and target_sq (for orth2 / orth3)
extern int8_t ORTH2_MID[NUM_SQUARES][4];     // paired with ORTH2_DEST
extern int8_t ORTH2_DEST[NUM_SQUARES][4];
extern uint8_t ORTH2_COUNT[NUM_SQUARES];

extern int8_t ORTH3_MID1[NUM_SQUARES][4];
extern int8_t ORTH3_MID2[NUM_SQUARES][4];
extern int8_t ORTH3_DEST[NUM_SQUARES][4];
extern uint8_t ORTH3_COUNT[NUM_SQUARES];

// Precomputed orthogonal line descriptors inside each half for fast Proper Victory checks
struct HalfLine {
    Bitboard mask;
    int8_t sqs[8];
    uint8_t len;
};

extern HalfLine HALF_LINES[2][38]; // 8 ranks + 8 files + 11 main diags + 11 anti diags = 38
extern uint8_t SQ_TO_HALF_LINES[NUM_SQUARES][4]; // indices into HALF_LINES[half] (0xFF = none)
extern int8_t ORTH1_COUNT[NUM_SQUARES]; // 2 corner, 3 edge, 4 interior

// Fast rank/file/diag masks
extern Bitboard FILE_MASK[FILES];
extern Bitboard RANK_MASK[RANKS];

void init_bitboards();

// Branchless first blocker helpers on orthogonal rays:
// Return target sq (0..127) and empty squares strictly between sq and blocker in out_d,
// or -1 if ray is unobstructed to the board edge.
inline int first_north(int sq, Bitboard occ, int& out_d) noexcept {
    Bitboard hit = occ & NORTH_MASK[sq];
    if (!hit) return -1;
    int t = hit.lsb();
    out_d = sq_rank(t) - sq_rank(sq) - 1;
    return t;
}

inline int first_south(int sq, Bitboard occ, int& out_d) noexcept {
    Bitboard hit = occ & SOUTH_MASK[sq];
    if (!hit) return -1;
    int t = hit.msb();
    out_d = sq_rank(sq) - sq_rank(t) - 1;
    return t;
}

inline int first_east(int sq, Bitboard occ, int& out_d) noexcept {
    Bitboard hit = occ & EAST_MASK[sq];
    if (!hit) return -1;
    int t = hit.lsb();
    out_d = sq_file(t) - sq_file(sq) - 1;
    return t;
}

inline int first_west(int sq, Bitboard occ, int& out_d) noexcept {
    Bitboard hit = occ & WEST_MASK[sq];
    if (!hit) return -1;
    int t = hit.msb();
    out_d = sq_file(sq) - sq_file(t) - 1;
    return t;
}

} // namespace rith
