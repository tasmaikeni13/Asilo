#pragma once

#include "bitboard.h"
#include "tables.h"
#include "types.h"

namespace rith {

struct CaptureUndo {
    int8_t sq;
    int8_t pid;
    uint8_t prev_pyr_mask;
    uint8_t new_pyr_mask;  // Exact post-capture pyramid mask (0 if fully removed)
    uint8_t removed_layer; // 0 = whole piece/pyramid; >0 = specific layer value removed
    uint16_t removed_value;
    uint8_t removed_digits;
    uint8_t removed_body;
    uint8_t kind;
};

struct StateInfo {
    uint64_t hash = 0;
    int16_t no_capture_plies = 0;
    int16_t plies_from_null = 0;
    int16_t ply = 0;
    uint8_t cap_bodies[2] = {0, 0};
    uint16_t cap_value[2] = {0, 0};
    uint16_t cap_digits[2] = {0, 0};
    Outcome outcome{};
    Move last_move = MOVE_NONE;
    int8_t moved_from = -1;
    int8_t moved_to = -1;
    int8_t moved_pid = -1;
    uint8_t moved_pyr_mask = 0;
    uint8_t num_captures = 0;
    CaptureUndo captures[MAX_CAPTURES_PER_MOVE];
    const StateInfo* prev = nullptr;
};

struct MoveEffect {
    int8_t target_sq;
    uint8_t kind;
    int8_t att_sq;
    int8_t att2_sq;
    uint16_t removed_layer; // 0 = whole; else value
    uint16_t removed_value;
    uint8_t removed_digits;
    uint8_t removed_body;
};

class Position {
public:
    int8_t board[NUM_SQUARES];      // piece_id (0..47) or -1
    int8_t piece_sq[NUM_PIECES];    // square (0..127) or -1 if captured
    uint8_t piece_mask[NUM_PIECES]; // pyramid layer mask if pyramid, else 0

    Bitboard occ_color[2];
    Bitboard occ_all;
    Bitboard by_shape[2][3];        // effective shapes (pyramid sets bits for remaining layer shapes)

    int8_t enemy_half_count[2];
    int side_to_move = WHITE;

    StateInfo* st = nullptr;

    void set_startpos(StateInfo& root_st);
    void set_empty(StateInfo& root_st, int side = WHITE);
    void place_piece(int sq, int pid, uint8_t custom_mask = 0xFF);
    void remove_piece_raw(int sq);
    void finalize_setup(StateInfo& root_st, int side,
                        int wb = 0, int wv = 0, int wd = 0,
                        int bb = 0, int bv = 0, int bd = 0,
                        int quiet_plies = 0);

    uint64_t compute_hash() const noexcept;
    void check_invariants() const;

    // Active values & shape helpers
    inline int piece_value(int pid) const noexcept {
        const auto& ps = PIECE_SPECS[pid];
        if (ps.shape == SHAPE_PYRAMID) return PYR_TOTAL[ps.color][piece_mask[pid]];
        return ps.value;
    }

    inline int active_values(int pid, int out[7]) const noexcept {
        const auto& ps = PIECE_SPECS[pid];
        if (ps.shape != SHAPE_PYRAMID) {
            out[0] = ps.value;
            return 1;
        }
        uint8_t mask = piece_mask[pid];
        int total = PYR_TOTAL[ps.color][mask];
        out[0] = total;
        int n = 1;
        int cnt = PYR_LAYER_COUNT[ps.color];
        for (int i = 0; i < cnt; ++i) {
            if ((mask >> i) & 1) {
                int lv = PYR_LAYERS[ps.color][i].value;
                if (lv != total) out[n++] = lv;
            }
        }
        return n;
    }

    inline uint8_t shape_mask_of(int pid) const noexcept {
        const auto& ps = PIECE_SPECS[pid];
        if (ps.shape == SHAPE_PYRAMID) return PYR_SHAPE_MASK[ps.color][piece_mask[pid]];
        return static_cast<uint8_t>(1u << ps.shape);
    }

    inline bool is_besieged(int sq, int attacker_color) const noexcept {
        Bitboard m = ORTH1_MASK[sq];
        return (occ_color[attacker_color] & m) == m;
    }

    // Fill out_bb with all friendly squares that can reach target_sq via normal move
    Bitboard attackers_reaching_normal(int target_sq, int attacker_color) const noexcept;

    // Fill out_vals with matching (value, is_whole, layer_idx_plus1) on target_pid
    int matching_values(int target_pid, int cand_val, uint16_t out_val[2], uint8_t out_whole[2], uint8_t out_lidx[2]) const noexcept;

    // Compute auto-triggered effects for normal move from_sq -> to_sq (leaves board unchanged)
    int compute_move_effects(int from_sq, int to_sq, MoveEffect out[MAX_CAPTURES_PER_MOVE]) const noexcept;

    // Quick check: does normal move from_sq -> to_sq trigger ANY capture?
    bool has_move_capture(int from_sq, int to_sq) const noexcept;

    // Repetition count of current st->hash (walking prev pointers)
    int repetition_count() const noexcept;

    // Make / unmake
    void make_move(Move m, StateInfo& new_st) noexcept;
    void make_move_cached(Move m, StateInfo& new_st, const MoveEffect* cached_effs, int cached_neff) noexcept;
    void unmake_move() noexcept;

    void make_null_move(StateInfo& new_st) noexcept;
    void unmake_null_move() noexcept;

    // Outcome evaluation
    bool check_proper_victory_on_line(int color, const HalfLine& hl, Outcome& out) const noexcept;
    bool find_best_proper_victory(int color, Outcome& out) const noexcept;
    Outcome evaluate_outcome(int last_mover, bool check_lines_all = false, int moved_to_sq = -1) const noexcept;

    std::string move_to_notation(Move m) const;
    std::string to_rfn() const;
    bool set_rfn(const std::string& rfn, StateInfo& root_st);
    std::string to_ascii() const;

private:
    void set_piece_bitboards(int sq, int pid) noexcept;
    void clear_piece_bitboards(int sq, int pid) noexcept;
    void refresh_pyramid_shape_bits(int sq, int pid) noexcept;
    void apply_effect_internal(const MoveEffect& eff, int capturer, StateInfo& new_st) noexcept;
};

} // namespace rith
