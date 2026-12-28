#pragma once

#include "eval_params.h"
#include "position.h"

#include <string>

namespace rith {

enum EvalMode : int {
    EVAL_MATERIAL_ONLY = 0,  // Baseline v0 comparison
    EVAL_CLASSICAL = 1,      // Classical domain evaluation (uses active EvalParams)
    EVAL_FULL = 1,           // Backwards-compatible alias for EVAL_CLASSICAL
    EVAL_NNUE = 2,           // Gen-1 NNUE (evaluated via nnue::AccStack in search/protocol)
    EVAL_CLASSICAL_ORIG = 3  // Untouched Phase 3 classical weights (for honest A/B)
};

int evaluate(const Position& pos, EvalMode mode = EVAL_FULL,
             const EvalParams& params = DEFAULT_EVAL_PARAMS) noexcept;

std::string dump_eval_breakdown(const Position& pos,
                                const EvalParams& params = DEFAULT_EVAL_PARAMS);

// Exact common-victory scoring curves and max surviving piece value (used for sound delta pruning / near-win checks)
int body_score(int bodies, const EvalParams& params = DEFAULT_EVAL_PARAMS) noexcept;
int goods_score(int goods, const EvalParams& params = DEFAULT_EVAL_PARAMS) noexcept;
int max_enemy_piece_value(const Position& pos, int color) noexcept;

// Fast tactical helper: return true if color currently has a stationary capture available
// (used to guard Null Move Pruning against blundered hanging pieces / sieges).
bool has_any_stationary_threat(const Position& pos, int color) noexcept;

// Fast helper: return true if piece moved from_sq -> to_sq would immediately be hanging
// (besieged or capturable via Meeting/Ambuscade/Assault/Eruption) after landing on to_sq.
// If out_cap_val is non-null, writes the max estimated value capturable from the moved piece.
bool is_moved_piece_hanging(const Position& pos, int from_sq, int to_sq,
                            int* out_max_loss = nullptr) noexcept;

// Fast helper: estimate whether a side is immediately threatening a Proper Victory (2-of-3 aligned in enemy half)
int count_progression_threats(const Position& pos, int color) noexcept;
bool has_progression_threat(const Position& pos, int color) noexcept;

// Ultra-fast check: does side `color` have an immediate 1-ply Proper Victory (quiet MOVE or FLY)?
// Returns the winning Move if found, else MOVE_NONE.
Move find_immediate_proper_win(const Position& pos, int color) noexcept;

} // namespace rith
