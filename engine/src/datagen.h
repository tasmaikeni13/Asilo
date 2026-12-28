#pragma once

#include <cstddef>
#include <cstdint>

namespace rith {

constexpr char RBIN_MAGIC[4] = {'R', 'T', 'H', 'N'};
constexpr uint32_t RBIN_VERSION = 1;

// Header flags (bitfield)
constexpr uint32_t RBIN_HDR_SCORE_STM_POV = 1u << 0;
constexpr uint32_t RBIN_HDR_EVAL_MODE_SHIFT = 1u;
constexpr uint32_t RBIN_HDR_EVAL_MODE_MASK = 3u << RBIN_HDR_EVAL_MODE_SHIFT;
constexpr uint32_t RBIN_HDR_SCORES_CLAMPED = 1u << 3;

// eval_mode stored in header bits 1..2
enum RbinEvalMode : uint32_t {
    RBIN_EVAL_CLASSICAL_ORIG  = 0,
    RBIN_EVAL_CLASSICAL_TUNED = 1,
    RBIN_EVAL_NNUE            = 2,
    RBIN_EVAL_OTHER           = 3
};

// Game outcome encoding (absolute White POV)
enum RbinOutcome : uint8_t {
    RBIN_OUTCOME_BLACK_WIN = 0,
    RBIN_OUTCOME_DRAW      = 1,
    RBIN_OUTCOME_WHITE_WIN = 2
};

// Game termination kind stored per record
enum RbinWinKind : uint8_t {
    RBIN_WIN_UNKNOWN          = 0,
    RBIN_WIN_PROPER_MAGNA     = 1,
    RBIN_WIN_PROPER_MAJOR     = 2,
    RBIN_WIN_PROPER_EXCELL    = 3,
    RBIN_WIN_DE_CORPORE       = 4,
    RBIN_WIN_DE_BONIS         = 5,
    RBIN_WIN_STALEMATE        = 6,
    RBIN_WIN_REPETITION       = 7,
    RBIN_WIN_QUIET_CLOCK      = 8,
    RBIN_WIN_ADJUDICATED_WIN  = 9,
    RBIN_WIN_ADJUDICATED_DRAW = 10,
    RBIN_WIN_MAX_PLIES_DRAW   = 11
};

// Per-position diagnostic/filter flags (record.pos_flags)
constexpr uint8_t RBIN_POS_BEST_IS_CAP       = 1u << 0;
constexpr uint8_t RBIN_POS_BEST_IS_FLY       = 1u << 1;
constexpr uint8_t RBIN_POS_IMM_PROPER_WIN    = 1u << 2;
constexpr uint8_t RBIN_POS_IN_RANDOM_OPENING = 1u << 3;
constexpr uint8_t RBIN_POS_STM_STAT_THREAT   = 1u << 4;
constexpr uint8_t RBIN_POS_OPP_STAT_THREAT   = 1u << 5;
constexpr uint8_t RBIN_POS_SCORE_IS_MATE     = 1u << 6;
constexpr uint8_t RBIN_POS_PYR_DAMAGED       = 1u << 7;

// 64-byte little-endian file header (naturally aligned, zero hidden padding)
struct DatagenHeader {
    char magic[4];           //  0..3:  "RTHN"
    uint32_t version;        //  4..7:  1
    uint32_t record_size;    //  8..11: 72
    uint32_t flags;          // 12..15: RBIN_HDR_*
    uint64_t num_records;    // 16..23
    uint64_t num_games;      // 24..31
    uint64_t seed;           // 32..39
    uint32_t nodes_per_move; // 40..43
    uint16_t rand_plies_min; // 44..45
    uint16_t rand_plies_max; // 46..47
    uint32_t eval_tag;       // 48..51: FNV-1a tag of eval config/file
    uint8_t reserved[12];    // 52..63: zeroed
};

// 72-byte little-endian position record (naturally aligned, zero hidden padding)
struct DatagenRecord {
    uint32_t game_id;        //  0..3:  unique per game in file (0..num_games-1)
    uint16_t ply;            //  4..5:  game ply from startpos
    uint8_t stm;             //  6:     0 = WHITE, 1 = BLACK
    uint8_t outcome;         //  7:     0 = BLACK win, 1 = DRAW, 2 = WHITE win
    int16_t score_cp;        //  8..9:  search score clamped [-30000,30000], STM POV
    uint8_t win_kind;        // 10:     RbinWinKind
    uint8_t pos_flags;       // 11:     RBIN_POS_*
    uint8_t sq[48];          // 12..59: 0..127 on board, 255 captured (PIECE_SPECS IDs)
    uint8_t w_pyr_mask;      // 60:     6-bit White P91 mask (0 if captured)
    uint8_t b_pyr_mask;      // 61:     5-bit Black P190 mask (0 if captured)
    uint8_t cap_bodies[2];   // 62..63: [WHITE, BLACK]
    uint16_t cap_value[2];   // 64..67: [WHITE, BLACK]
    uint8_t quiet_clock;     // 68:     0..100
    uint8_t cap_digits[2];   // 69..70: [WHITE, BLACK] (zero-loss RFN reconstruction)
    uint8_t pad;             // 71:     0
};

static_assert(sizeof(DatagenHeader) == 64, "DatagenHeader must be exactly 64 bytes");
static_assert(sizeof(DatagenRecord) == 72, "DatagenRecord must be exactly 72 bytes");
static_assert(offsetof(DatagenHeader, num_records) == 16, "num_records offset mismatch");
static_assert(offsetof(DatagenHeader, eval_tag) == 48, "eval_tag offset mismatch");
static_assert(offsetof(DatagenRecord, sq) == 12, "sq offset mismatch");
static_assert(offsetof(DatagenRecord, w_pyr_mask) == 60, "w_pyr_mask offset mismatch");
static_assert(offsetof(DatagenRecord, cap_value) == 64, "cap_value offset mismatch");
static_assert(offsetof(DatagenRecord, quiet_clock) == 68, "quiet_clock offset mismatch");
static_assert(offsetof(DatagenRecord, cap_digits) == 69, "cap_digits offset mismatch");

// CLI entry point invoked by main.cpp when argv[1] == "--datagen".
// Returns 0 on success, non-zero on invalid args or I/O error.
int run_datagen(int argc, char** argv);

} // namespace rith
