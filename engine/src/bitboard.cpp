#include "bitboard.h"

#include <cstring>

namespace rith {

Bitboard DIAG1_MASK[NUM_SQUARES];
Bitboard ORTH1_MASK[NUM_SQUARES];
Bitboard ORTH2_MASK[NUM_SQUARES];
Bitboard ORTH3_MASK[NUM_SQUARES];
Bitboard FLY_TRI_MASK[NUM_SQUARES];
Bitboard FLY_SQ_MASK[NUM_SQUARES];

Bitboard NORTH_MASK[NUM_SQUARES];
Bitboard SOUTH_MASK[NUM_SQUARES];
Bitboard EAST_MASK[NUM_SQUARES];
Bitboard WEST_MASK[NUM_SQUARES];

int8_t ORTH2_MID[NUM_SQUARES][4];
int8_t ORTH2_DEST[NUM_SQUARES][4];
uint8_t ORTH2_COUNT[NUM_SQUARES];

int8_t ORTH3_MID1[NUM_SQUARES][4];
int8_t ORTH3_MID2[NUM_SQUARES][4];
int8_t ORTH3_DEST[NUM_SQUARES][4];
uint8_t ORTH3_COUNT[NUM_SQUARES];

HalfLine HALF_LINES[2][38];
uint8_t SQ_TO_HALF_LINES[NUM_SQUARES][4];
int8_t ORTH1_COUNT[NUM_SQUARES];

Bitboard FILE_MASK[FILES];
Bitboard RANK_MASK[RANKS];

void init_bitboards() {
    for (int i = 0; i < NUM_SQUARES; ++i) {
        DIAG1_MASK[i] = BB_EMPTY;
        ORTH1_MASK[i] = BB_EMPTY;
        ORTH2_MASK[i] = BB_EMPTY;
        ORTH3_MASK[i] = BB_EMPTY;
        FLY_TRI_MASK[i] = BB_EMPTY;
        FLY_SQ_MASK[i] = BB_EMPTY;
        NORTH_MASK[i] = BB_EMPTY;
        SOUTH_MASK[i] = BB_EMPTY;
        EAST_MASK[i] = BB_EMPTY;
        WEST_MASK[i] = BB_EMPTY;
    }
    std::memset(ORTH2_COUNT, 0, sizeof(ORTH2_COUNT));
    std::memset(ORTH3_COUNT, 0, sizeof(ORTH3_COUNT));
    std::memset(SQ_TO_HALF_LINES, 0xFF, sizeof(SQ_TO_HALF_LINES));
    for (int f = 0; f < FILES; ++f) FILE_MASK[f] = BB_EMPTY;
    for (int r = 0; r < RANKS; ++r) RANK_MASK[r] = BB_EMPTY;

    for (int f = 0; f < FILES; ++f) {
        for (int r = 0; r < RANKS; ++r) {
            int sq = make_sq(f, r);
            FILE_MASK[f].set(sq);
            RANK_MASK[r].set(sq);
        }
    }

    static constexpr int D1[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    static constexpr int O1[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static constexpr int O2[4][2] = {{2, 0}, {-2, 0}, {0, 2}, {0, -2}};
    static constexpr int O3[4][2] = {{3, 0}, {-3, 0}, {0, 3}, {0, -3}};
    static constexpr int FT[8][2] = {{2, 1}, {2, -1}, {-2, 1}, {-2, -1}, {1, 2}, {1, -2}, {-1, 2}, {-1, -2}};
    static constexpr int FS[8][2] = {{3, 1}, {3, -1}, {-3, 1}, {-3, -1}, {1, 3}, {1, -3}, {-1, 3}, {-1, -3}};

    auto inb = [](int f, int r) { return f >= 0 && f < FILES && r >= 0 && r < RANKS; };

    for (int r = 0; r < RANKS; ++r) {
        for (int f = 0; f < FILES; ++f) {
            int sq = make_sq(f, r);

            for (auto& d : D1) {
                if (inb(f + d[0], r + d[1])) DIAG1_MASK[sq].set(make_sq(f + d[0], r + d[1]));
            }
            int oc = 0;
            for (auto& d : O1) {
                if (inb(f + d[0], r + d[1])) {
                    ORTH1_MASK[sq].set(make_sq(f + d[0], r + d[1]));
                    ++oc;
                }
            }
            ORTH1_COUNT[sq] = static_cast<int8_t>(oc);

            int c2 = 0;
            for (auto& d : O2) {
                int nf = f + d[0], nr = r + d[1];
                if (inb(nf, nr)) {
                    int dst = make_sq(nf, nr);
                    ORTH2_MASK[sq].set(dst);
                    ORTH2_MID[sq][c2] = static_cast<int8_t>(make_sq(f + d[0] / 2, r + d[1] / 2));
                    ORTH2_DEST[sq][c2] = static_cast<int8_t>(dst);
                    ++c2;
                }
            }
            ORTH2_COUNT[sq] = static_cast<uint8_t>(c2);

            int c3 = 0;
            for (auto& d : O3) {
                int nf = f + d[0], nr = r + d[1];
                if (inb(nf, nr)) {
                    int sf = d[0] == 0 ? 0 : (d[0] > 0 ? 1 : -1);
                    int sr = d[1] == 0 ? 0 : (d[1] > 0 ? 1 : -1);
                    int dst = make_sq(nf, nr);
                    ORTH3_MASK[sq].set(dst);
                    ORTH3_MID1[sq][c3] = static_cast<int8_t>(make_sq(f + sf, r + sr));
                    ORTH3_MID2[sq][c3] = static_cast<int8_t>(make_sq(f + 2 * sf, r + 2 * sr));
                    ORTH3_DEST[sq][c3] = static_cast<int8_t>(dst);
                    ++c3;
                }
            }
            ORTH3_COUNT[sq] = static_cast<uint8_t>(c3);

            for (auto& d : FT) {
                if (inb(f + d[0], r + d[1])) FLY_TRI_MASK[sq].set(make_sq(f + d[0], r + d[1]));
            }
            for (auto& d : FS) {
                if (inb(f + d[0], r + d[1])) FLY_SQ_MASK[sq].set(make_sq(f + d[0], r + d[1]));
            }

            for (int rr = r + 1; rr < RANKS; ++rr) NORTH_MASK[sq].set(make_sq(f, rr));
            for (int rr = r - 1; rr >= 0; --rr) SOUTH_MASK[sq].set(make_sq(f, rr));
            for (int ff = f + 1; ff < FILES; ++ff) EAST_MASK[sq].set(make_sq(ff, r));
            for (int ff = f - 1; ff >= 0; --ff) WEST_MASK[sq].set(make_sq(ff, r));
        }
    }

    // Build HALF_LINES[half]: half=0 is ranks 0..7 (White camp, enemy for Black);
    //                         half=1 is ranks 8..15 (Black camp, enemy for White).
    for (int half = 0; half < 2; ++half) {
        int r0 = half * 8;
        int idx = 0;
        // 8 ranks
        for (int dr = 0; dr < 8; ++dr) {
            HalfLine& hl = HALF_LINES[half][idx];
            hl.mask = BB_EMPTY;
            hl.len = 8;
            for (int f = 0; f < 8; ++f) {
                int sq = make_sq(f, r0 + dr);
                hl.mask.set(sq);
                hl.sqs[f] = static_cast<int8_t>(sq);
                SQ_TO_HALF_LINES[sq][0] = static_cast<uint8_t>(idx);
            }
            ++idx;
        }
        // 8 files
        for (int f = 0; f < 8; ++f) {
            HalfLine& hl = HALF_LINES[half][idx];
            hl.mask = BB_EMPTY;
            hl.len = 8;
            for (int dr = 0; dr < 8; ++dr) {
                int sq = make_sq(f, r0 + dr);
                hl.mask.set(sq);
                hl.sqs[dr] = static_cast<int8_t>(sq);
                SQ_TO_HALF_LINES[sq][1] = static_cast<uint8_t>(idx);
            }
            ++idx;
        }
        // 11 main diagonals (f - dr in [-5..5])
        for (int d = -5; d <= 5; ++d) {
            HalfLine& hl = HALF_LINES[half][idx];
            hl.mask = BB_EMPTY;
            int len = 0;
            for (int dr = 0; dr < 8; ++dr) {
                int f = dr + d;
                if (f >= 0 && f < 8) {
                    int sq = make_sq(f, r0 + dr);
                    hl.mask.set(sq);
                    hl.sqs[len++] = static_cast<int8_t>(sq);
                    SQ_TO_HALF_LINES[sq][2] = static_cast<uint8_t>(idx);
                }
            }
            hl.len = static_cast<uint8_t>(len);
            ++idx;
        }
        // 11 anti diagonals (f + dr in [2..12])
        for (int s = 2; s <= 12; ++s) {
            HalfLine& hl = HALF_LINES[half][idx];
            hl.mask = BB_EMPTY;
            int len = 0;
            for (int dr = 0; dr < 8; ++dr) {
                int f = s - dr;
                if (f >= 0 && f < 8) {
                    int sq = make_sq(f, r0 + dr);
                    hl.mask.set(sq);
                    hl.sqs[len++] = static_cast<int8_t>(sq);
                    SQ_TO_HALF_LINES[sq][3] = static_cast<uint8_t>(idx);
                }
            }
            hl.len = static_cast<uint8_t>(len);
            ++idx;
        }
    }
}

} // namespace rith
