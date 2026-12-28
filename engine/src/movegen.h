#pragma once

#include "position.h"

namespace rith {

constexpr int MAX_CACHED_EFFS = 48;

struct CapSummary {
    uint16_t value = 0;
    uint8_t bodies = 0;
    uint8_t flags = 0;      // bit0=pyr_hit, bit1=is_stationary
    int8_t eff_slot = -1;   // index into caller's MoveEffect slab, or -1
    uint8_t eff_count = 0;
    int8_t primary_tpid = -1;
    uint8_t cap_kind = 0;   // 0=move-capture, 1..5=stationary CapKind
};
static_assert(sizeof(CapSummary) == 8, "CapSummary should be 8 bytes");

// Returns number of moves written into out[]
int generate_all_moves(const Position& pos, Move out[MAX_MOVES]) noexcept;
int generate_stationary_captures(const Position& pos, Move out[MAX_MOVES]) noexcept;
int generate_stationary_captures(const Position& pos, Move* out, int max_out) noexcept;
int generate_stationary_captures_summary(const Position& pos, Move* out, CapSummary* sum, int max_out) noexcept;
int generate_capture_moves_only(const Position& pos, Move out[MAX_MOVES]) noexcept;
int generate_capture_moves_summary(const Position& pos, Move out[MAX_MOVES], CapSummary sum[MAX_MOVES],
                                   MoveEffect (*eff_buf)[MAX_CAPTURES_PER_MOVE], int eff_buf_cap) noexcept;
int generate_quiet_moves_only(const Position& pos, Move out[MAX_MOVES]) noexcept;

// Single-pass split generator: computes compute_move_effects() at most once per normal move,
// separating captures (with summary + optional cached MoveEffects) and quiets in one pass.
void generate_split_moves(const Position& pos,
                          Move caps[MAX_MOVES], CapSummary cap_sum[MAX_MOVES], int& n_caps,
                          Move quiets[MAX_MOVES], int& n_quiets,
                          MoveEffect (*eff_buf)[MAX_CAPTURES_PER_MOVE], int eff_buf_cap) noexcept;

bool has_any_legal_move(const Position& pos) noexcept;
bool is_pseudo_move_legal(const Position& pos, Move m) noexcept;

// Fast helper: estimate capture value gain of any Move without mutating position
int move_capture_value(const Position& pos, Move m, int& out_bodies, bool& out_pyr_hit) noexcept;

// Fill CapSummary for a stationary capture move in O(1)
CapSummary stationary_capture_summary(const Position& pos, Move m) noexcept;

} // namespace rith
