#include "position.h"
#include "movegen.h"

#include <algorithm>
#include <cassert>
#include <sstream>
#include <vector>

namespace rith {

void Position::set_piece_bitboards(int sq, int pid) noexcept {
    const auto& ps = PIECE_SPECS[pid];
    occ_color[ps.color].set(sq);
    occ_all.set(sq);
    uint8_t sm = (ps.shape == SHAPE_PYRAMID)
        ? PYR_SHAPE_MASK[ps.color][piece_mask[pid]]
        : static_cast<uint8_t>(1u << ps.shape);
    if (sm & 1) by_shape[ps.color][0].set(sq);
    if (sm & 2) by_shape[ps.color][1].set(sq);
    if (sm & 4) by_shape[ps.color][2].set(sq);
    if (is_enemy_half(ps.color, sq)) ++enemy_half_count[ps.color];
}

void Position::clear_piece_bitboards(int sq, int pid) noexcept {
    const auto& ps = PIECE_SPECS[pid];
    occ_color[ps.color].clear(sq);
    occ_all.clear(sq);
    by_shape[ps.color][0].clear(sq);
    by_shape[ps.color][1].clear(sq);
    by_shape[ps.color][2].clear(sq);
    if (is_enemy_half(ps.color, sq)) --enemy_half_count[ps.color];
}

void Position::refresh_pyramid_shape_bits(int sq, int pid) noexcept {
    const auto& ps = PIECE_SPECS[pid];
    uint8_t sm = PYR_SHAPE_MASK[ps.color][piece_mask[pid]];
    by_shape[ps.color][0].clear(sq);
    by_shape[ps.color][1].clear(sq);
    by_shape[ps.color][2].clear(sq);
    if (sm & 1) by_shape[ps.color][0].set(sq);
    if (sm & 2) by_shape[ps.color][1].set(sq);
    if (sm & 4) by_shape[ps.color][2].set(sq);
}

void Position::set_empty(StateInfo& root_st, int side) {
    std::memset(board, -1, sizeof(board));
    std::memset(piece_sq, -1, sizeof(piece_sq));
    std::memset(piece_mask, 0, sizeof(piece_mask));
    occ_color[0] = occ_color[1] = occ_all = BB_EMPTY;
    for (int c = 0; c < 2; ++c)
        for (int s = 0; s < 3; ++s) by_shape[c][s] = BB_EMPTY;
    enemy_half_count[0] = enemy_half_count[1] = 0;
    side_to_move = side;
    root_st = StateInfo{};
    st = &root_st;
    st->hash = compute_hash();
}

void Position::set_startpos(StateInfo& root_st) {
    set_empty(root_st, WHITE);
    for (int pid = 0; pid < NUM_PIECES; ++pid) {
        place_piece(PIECE_SPECS[pid].init_sq, pid);
    }
    finalize_setup(root_st, WHITE);
}

void Position::place_piece(int sq, int pid, uint8_t custom_mask) {
    const auto& ps = PIECE_SPECS[pid];
    if (board[sq] >= 0) remove_piece_raw(sq);
    if (piece_sq[pid] >= 0) remove_piece_raw(piece_sq[pid]);
    board[sq] = static_cast<int8_t>(pid);
    piece_sq[pid] = static_cast<int8_t>(sq);
    piece_mask[pid] = (ps.shape == SHAPE_PYRAMID)
        ? (custom_mask == 0xFF ? ps.full_mask : custom_mask)
        : 0;
    set_piece_bitboards(sq, pid);
}

void Position::remove_piece_raw(int sq) {
    int pid = board[sq];
    if (pid < 0) return;
    clear_piece_bitboards(sq, pid);
    board[sq] = -1;
    piece_sq[pid] = -1;
    piece_mask[pid] = 0;
}

void Position::finalize_setup(StateInfo& root_st, int side,
                              int wb, int wv, int wd,
                              int bb, int bv, int bd,
                              int quiet_plies) {
    side_to_move = side;
    root_st = StateInfo{};
    root_st.cap_bodies[WHITE] = static_cast<uint8_t>(wb);
    root_st.cap_value[WHITE] = static_cast<uint16_t>(wv);
    root_st.cap_digits[WHITE] = static_cast<uint16_t>(wd);
    root_st.cap_bodies[BLACK] = static_cast<uint8_t>(bb);
    root_st.cap_value[BLACK] = static_cast<uint16_t>(bv);
    root_st.cap_digits[BLACK] = static_cast<uint16_t>(bd);
    root_st.no_capture_plies = static_cast<int16_t>(quiet_plies);
    root_st.hash = compute_hash();
    st = &root_st;
    st->outcome = evaluate_outcome(other_color(side), true, -1);
}

uint64_t Position::compute_hash() const noexcept {
    uint64_t h = 0;
    Bitboard occ = occ_all;
    while (occ) {
        int sq = occ.pop_lsb();
        int pid = board[sq];
        h ^= piece_zobrist(sq, pid, piece_mask[pid]);
    }
    if (side_to_move == BLACK) h ^= ZOBRIST_SIDE_KEY;
    return h;
}

void Position::check_invariants() const {
    assert(st != nullptr);
    assert(side_to_move == WHITE || side_to_move == BLACK);
    assert(st->hash == compute_hash());
    assert(st->num_captures <= MAX_CAPTURES_PER_MOVE);
    assert(st->no_capture_plies >= 0);
    assert(st->plies_from_null >= 0);
    assert((occ_color[0] & occ_color[1]).empty());
    assert((occ_color[0] | occ_color[1]) == occ_all);
#ifndef NDEBUG
    Bitboard exp_color[2] = {BB_EMPTY, BB_EMPTY};
    Bitboard exp_shape[2][3] = {
        {BB_EMPTY, BB_EMPTY, BB_EMPTY},
        {BB_EMPTY, BB_EMPTY, BB_EMPTY}
    };
    int exp_eh[2] = {0, 0};
    bool seen_pid[NUM_PIECES] = {};

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        int pid = board[sq];
        if (pid < 0) {
            assert(pid == -1);
            continue;
        }
        assert(pid >= 0 && pid < NUM_PIECES);
        assert(!seen_pid[pid]);
        seen_pid[pid] = true;
        assert(piece_sq[pid] == sq);

        const auto& ps = PIECE_SPECS[pid];
        exp_color[ps.color].set(sq);
        uint8_t sm = 0;
        if (ps.shape == SHAPE_PYRAMID) {
            assert(piece_mask[pid] != 0);
            assert((piece_mask[pid] & ~ps.full_mask) == 0);
            sm = PYR_SHAPE_MASK[ps.color][piece_mask[pid]];
        } else {
            assert(piece_mask[pid] == 0);
            sm = static_cast<uint8_t>(1u << ps.shape);
        }
        if (sm & 1) exp_shape[ps.color][0].set(sq);
        if (sm & 2) exp_shape[ps.color][1].set(sq);
        if (sm & 4) exp_shape[ps.color][2].set(sq);
        if (is_enemy_half(ps.color, sq)) ++exp_eh[ps.color];
    }

    for (int pid = 0; pid < NUM_PIECES; ++pid) {
        int sq = piece_sq[pid];
        if (sq >= 0) {
            assert(sq < NUM_SQUARES);
            assert(board[sq] == pid);
            assert(seen_pid[pid]);
        } else {
            assert(sq == -1);
            assert(!seen_pid[pid]);
            assert(piece_mask[pid] == 0);
        }
    }

    assert(occ_color[0] == exp_color[0]);
    assert(occ_color[1] == exp_color[1]);
    assert(occ_all == (exp_color[0] | exp_color[1]));
    for (int c = 0; c < 2; ++c) {
        assert(enemy_half_count[c] == exp_eh[c]);
        for (int s = 0; s < 3; ++s) {
            assert(by_shape[c][s] == exp_shape[c][s]);
        }
    }
#else
    int eh0 = (occ_color[WHITE] & BB_BLACK_HALF).popcount();
    int eh1 = (occ_color[BLACK] & BB_WHITE_HALF).popcount();
    (void)eh0;
    (void)eh1;
    assert(enemy_half_count[0] == eh0);
    assert(enemy_half_count[1] == eh1);
#endif
}

Bitboard Position::attackers_reaching_normal(int target_sq, int attacker_color) const noexcept {
    Bitboard res = DIAG1_MASK[target_sq] & by_shape[attacker_color][SHAPE_CIRCLE];

    // Triangles (orth 2, clear mid)
    Bitboard tri = by_shape[attacker_color][SHAPE_TRIANGLE];
    if ((ORTH2_MASK[target_sq] & tri).any()) {
        int cnt = ORTH2_COUNT[target_sq];
        for (int i = 0; i < cnt; ++i) {
            int dst = ORTH2_DEST[target_sq][i];
            if (tri.test(dst) && !occ_all.test(ORTH2_MID[target_sq][i])) {
                res.set(dst);
            }
        }
    }

    // Squares (orth 3, clear mid1 & mid2)
    Bitboard sqb = by_shape[attacker_color][SHAPE_SQUARE];
    if ((ORTH3_MASK[target_sq] & sqb).any()) {
        int cnt = ORTH3_COUNT[target_sq];
        for (int i = 0; i < cnt; ++i) {
            int dst = ORTH3_DEST[target_sq][i];
            if (sqb.test(dst)
                && !occ_all.test(ORTH3_MID1[target_sq][i])
                && !occ_all.test(ORTH3_MID2[target_sq][i])) {
                res.set(dst);
            }
        }
    }
    return res;
}

int Position::matching_values(int target_pid, int cand_val,
                              uint16_t out_val[2], uint8_t out_whole[2], uint8_t out_lidx[2]) const noexcept {
    const auto& ps = PIECE_SPECS[target_pid];
    if (ps.shape != SHAPE_PYRAMID) {
        if (ps.value == cand_val) {
            out_val[0] = static_cast<uint16_t>(cand_val);
            out_whole[0] = 1;
            out_lidx[0] = 0;
            return 1;
        }
        return 0;
    }
    uint8_t mask = piece_mask[target_pid];
    if (mask == 0) return 0;
    int total = PYR_TOTAL[ps.color][mask];
    int n = 0;
    if (cand_val == total) {
        out_val[n] = static_cast<uint16_t>(total);
        out_whole[n] = 1;
        out_lidx[n] = 0;
        ++n;
    }
    int cnt = PYR_LAYER_COUNT[ps.color];
    for (int i = 0; i < cnt; ++i) {
        if ((mask >> i) & 1) {
            int lv = PYR_LAYERS[ps.color][i].value;
            if (lv == cand_val && lv != total) {
                out_val[n] = static_cast<uint16_t>(lv);
                out_whole[n] = 0;
                out_lidx[n] = static_cast<uint8_t>(i + 1);
                ++n;
            }
        }
    }
    return n;
}

static inline void consider_effect(
    MoveEffect buf[MAX_CAPTURES_PER_MOVE],
    int& count,
    const MoveEffect& cand
) noexcept {
    for (int i = 0; i < count; ++i) {
        if (buf[i].target_sq == cand.target_sq) {
            if (cand.removed_value > buf[i].removed_value
                || (cand.removed_value == buf[i].removed_value && cand.removed_body > buf[i].removed_body)) {
                buf[i] = cand;
            }
            return;
        }
    }
    if (count < MAX_CAPTURES_PER_MOVE) buf[count++] = cand;
}

static inline MoveEffect make_eff_from_match(
    int tsq, int tpid, uint8_t tmask, uint8_t kind, int asq, int a2sq,
    uint16_t mv, uint8_t is_whole
) noexcept {
    const auto& tps = PIECE_SPECS[tpid];
    MoveEffect e{};
    e.target_sq = static_cast<int8_t>(tsq);
    e.kind = kind;
    e.att_sq = static_cast<int8_t>(asq);
    e.att2_sq = static_cast<int8_t>(a2sq);
    if (tps.shape == SHAPE_PYRAMID) {
        int total = PYR_TOTAL[tps.color][tmask];
        if (is_whole || kind == CAP_SIEGE) {
            e.removed_layer = 0;
            e.removed_value = static_cast<uint16_t>(total);
            e.removed_digits = static_cast<uint8_t>(count_digits(total));
            e.removed_body = 1;
        } else {
            e.removed_layer = mv;
            e.removed_value = mv;
            e.removed_digits = static_cast<uint8_t>(count_digits(mv));
            e.removed_body = (PYR_POPCNT[tmask] == 1) ? 1 : 0;
        }
    } else {
        e.removed_layer = 0;
        e.removed_value = tps.value;
        e.removed_digits = static_cast<uint8_t>(count_digits(tps.value));
        e.removed_body = 1;
    }
    return e;
}

int Position::compute_move_effects(int from_sq, int to_sq, MoveEffect out[MAX_CAPTURES_PER_MOVE]) const noexcept {
    int pid = board[from_sq];
    if (pid < 0 || from_sq == to_sq) return 0;
    assert(board[to_sq] == -1);
    const auto& ps = PIECE_SPECS[pid];
    int mover = ps.color;
    int enemy = other_color(mover);

    // Compute post-move occupancy and bitboards locally (zero mutation, thread-safe)
    Bitboard occ_after = occ_all;
    occ_after.clear(from_sq);
    occ_after.set(to_sq);

    Bitboard occ_mover_after = occ_color[mover];
    occ_mover_after.clear(from_sq);
    occ_mover_after.set(to_sq);

    const Bitboard occ_enemy = occ_color[enemy];

    uint8_t sm = shape_mask_of(pid);
    Bitboard by_shape_mover_after[3] = {
        by_shape[mover][0], by_shape[mover][1], by_shape[mover][2]
    };
    for (int s = 0; s < 3; ++s) {
        by_shape_mover_after[s].clear(from_sq);
        if (sm & (1u << s)) by_shape_mover_after[s].set(to_sq);
    }

    auto pid_after = [&](int sq) noexcept -> int {
        return (sq == to_sq) ? pid : board[sq];
    };

    auto attackers_reaching_normal_after = [&](int target_sq) noexcept -> Bitboard {
        Bitboard res = DIAG1_MASK[target_sq] & by_shape_mover_after[SHAPE_CIRCLE];

        Bitboard tri = by_shape_mover_after[SHAPE_TRIANGLE];
        if ((ORTH2_MASK[target_sq] & tri).any()) {
            int cnt = ORTH2_COUNT[target_sq];
            for (int i = 0; i < cnt; ++i) {
                int dst = ORTH2_DEST[target_sq][i];
                if (tri.test(dst) && !occ_after.test(ORTH2_MID[target_sq][i])) {
                    res.set(dst);
                }
            }
        }

        Bitboard sqb = by_shape_mover_after[SHAPE_SQUARE];
        if ((ORTH3_MASK[target_sq] & sqb).any()) {
            int cnt = ORTH3_COUNT[target_sq];
            for (int i = 0; i < cnt; ++i) {
                int dst = ORTH3_DEST[target_sq][i];
                if (sqb.test(dst)
                    && !occ_after.test(ORTH3_MID1[target_sq][i])
                    && !occ_after.test(ORTH3_MID2[target_sq][i])) {
                    res.set(dst);
                }
            }
        }
        return res;
    };

    int count = 0;
    int avals[7];
    int nav = active_values(pid, avals);

    auto test_ray_pair = [&](int att_sq, int tgt_sq, int d) noexcept {
        if (d < 2) return;
        int apid = pid_after(att_sq);
        int tpid = pid_after(tgt_sq);
        int av_arr[7];
        int na = active_values(apid, av_arr);
        uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
        for (int i = 0; i < na; ++i) {
            int av = av_arr[i];
            int nm = matching_values(tpid, av * d, mval, mwh, mli);
            for (int k = 0; k < nm; ++k) {
                consider_effect(out, count, make_eff_from_match(
                    tgt_sq, tpid, piece_mask[tpid], CAP_ASSAULT, att_sq, -1, mval[k], mwh[k]));
            }
            if (av % d == 0) {
                nm = matching_values(tpid, av / d, mval, mwh, mli);
                for (int k = 0; k < nm; ++k) {
                    consider_effect(out, count, make_eff_from_match(
                        tgt_sq, tpid, piece_mask[tpid], CAP_ERUPTION, att_sq, -1, mval[k], mwh[k]));
                }
            }
        }
    };

    // 1. Assault & Eruption along 4 rays from to_sq
    int d = 0, tsq;
    tsq = first_north(to_sq, occ_after, d);
    if (tsq >= 0 && occ_enemy.test(tsq)) test_ray_pair(to_sq, tsq, d);
    tsq = first_south(to_sq, occ_after, d);
    if (tsq >= 0 && occ_enemy.test(tsq)) test_ray_pair(to_sq, tsq, d);
    tsq = first_east(to_sq, occ_after, d);
    if (tsq >= 0 && occ_enemy.test(tsq)) test_ray_pair(to_sq, tsq, d);
    tsq = first_west(to_sq, occ_after, d);
    if (tsq >= 0 && occ_enemy.test(tsq)) test_ray_pair(to_sq, tsq, d);

    // 2. Discovered Assault & Eruption through vacated from_sq
    int d1 = 0, d2 = 0, sq1, sq2;
    sq1 = first_east(from_sq, occ_after, d1);
    sq2 = first_west(from_sq, occ_after, d2);
    if (sq1 >= 0 && sq2 >= 0) {
        int c1 = PIECE_SPECS[pid_after(sq1)].color;
        int c2 = PIECE_SPECS[pid_after(sq2)].color;
        if (c1 != c2) {
            if (c1 == mover) test_ray_pair(sq1, sq2, d1 + d2 + 1);
            else test_ray_pair(sq2, sq1, d1 + d2 + 1);
        }
    }
    sq1 = first_north(from_sq, occ_after, d1);
    sq2 = first_south(from_sq, occ_after, d2);
    if (sq1 >= 0 && sq2 >= 0) {
        int c1 = PIECE_SPECS[pid_after(sq1)].color;
        int c2 = PIECE_SPECS[pid_after(sq2)].color;
        if (c1 != c2) {
            if (c1 == mover) test_ray_pair(sq1, sq2, d1 + d2 + 1);
            else test_ray_pair(sq2, sq1, d1 + d2 + 1);
        }
    }

    // 3. Ambuscade involving moved piece on to_sq as one of the two attackers
    Bitboard reach_targets = BB_EMPTY;
    if (sm & 1) reach_targets |= DIAG1_MASK[to_sq];
    if (sm & 2) {
        int cnt = ORTH2_COUNT[to_sq];
        for (int i = 0; i < cnt; ++i)
            if (!occ_after.test(ORTH2_MID[to_sq][i])) reach_targets.set(ORTH2_DEST[to_sq][i]);
    }
    if (sm & 4) {
        int cnt = ORTH3_COUNT[to_sq];
        for (int i = 0; i < cnt; ++i)
            if (!occ_after.test(ORTH3_MID1[to_sq][i]) && !occ_after.test(ORTH3_MID2[to_sq][i]))
                reach_targets.set(ORTH3_DEST[to_sq][i]);
    }
    Bitboard amb_targets = reach_targets & occ_enemy;
    while (amb_targets) {
        int esq = amb_targets.pop_lsb();
        int tpid = board[esq];
        Bitboard allies = attackers_reaching_normal_after(esq);
        allies.clear(to_sq);
        while (allies) {
            int a2sq = allies.pop_lsb();
            int a2pid = board[a2sq];
            int v2_arr[7];
            int n2 = active_values(a2pid, v2_arr);
            uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
            for (int i = 0; i < nav; ++i) {
                int v1 = avals[i];
                for (int j = 0; j < n2; ++j) {
                    int v2 = v2_arr[j];
                    int nm = matching_values(tpid, v1 + v2, mval, mwh, mli);
                    for (int k = 0; k < nm; ++k) {
                        consider_effect(out, count, make_eff_from_match(
                            esq, tpid, piece_mask[tpid], CAP_AMBUSCADE, to_sq, a2sq, mval[k], mwh[k]));
                    }
                    if (v1 != v2) {
                        int diff = v1 > v2 ? (v1 - v2) : (v2 - v1);
                        nm = matching_values(tpid, diff, mval, mwh, mli);
                        for (int k = 0; k < nm; ++k) {
                            consider_effect(out, count, make_eff_from_match(
                                esq, tpid, piece_mask[tpid], CAP_AMBUSCADE, to_sq, a2sq, mval[k], mwh[k]));
                        }
                    }
                }
            }
        }
    }

    // 4. Siege on enemy pieces orthogonally adjacent to to_sq
    Bitboard adj_enemies = ORTH1_MASK[to_sq] & occ_enemy;
    while (adj_enemies) {
        int esq = adj_enemies.pop_lsb();
        if ((occ_mover_after & ORTH1_MASK[esq]) == ORTH1_MASK[esq]) {
            int tpid = board[esq];
            consider_effect(out, count, make_eff_from_match(
                esq, tpid, piece_mask[tpid], CAP_SIEGE, to_sq, -1, 0, 1));
        }
    }

    // Sort effects by ascending target_sq for deterministic parity with Python
    for (int i = 1; i < count; ++i) {
        MoveEffect key = out[i];
        int j = i - 1;
        while (j >= 0 && out[j].target_sq > key.target_sq) {
            out[j + 1] = out[j];
            --j;
        }
        out[j + 1] = key;
    }
    return count;
}

bool Position::has_move_capture(int from_sq, int to_sq) const noexcept {
    MoveEffect tmp[MAX_CAPTURES_PER_MOVE];
    return compute_move_effects(from_sq, to_sq, tmp) > 0;
}

void Position::apply_effect_internal(const MoveEffect& eff, int capturer, StateInfo& new_st) noexcept {
    int tsq = eff.target_sq;
    int tpid = board[tsq];
    if (tpid < 0) return;
    assert(new_st.num_captures < MAX_CAPTURES_PER_MOVE);

    CaptureUndo& u = new_st.captures[new_st.num_captures++];
    u.sq = static_cast<int8_t>(tsq);
    u.pid = static_cast<int8_t>(tpid);
    u.prev_pyr_mask = piece_mask[tpid];
    u.new_pyr_mask = 0;
    u.removed_layer = static_cast<uint8_t>(eff.removed_layer);
    u.removed_value = eff.removed_value;
    u.removed_digits = eff.removed_digits;
    u.removed_body = eff.removed_body;
    u.kind = eff.kind;

    new_st.hash ^= piece_zobrist(tsq, tpid, piece_mask[tpid]);

    const auto& tps = PIECE_SPECS[tpid];
    if (tps.shape == SHAPE_PYRAMID && eff.removed_layer > 0) {
        int cnt = PYR_LAYER_COUNT[tps.color];
        int bit = -1;
        for (int i = 0; i < cnt; ++i) {
            if (((piece_mask[tpid] >> i) & 1) && PYR_LAYERS[tps.color][i].value == eff.removed_layer) {
                bit = i;
                break;
            }
        }
        assert(bit >= 0);
        piece_mask[tpid] &= static_cast<uint8_t>(~(1u << bit));
        u.new_pyr_mask = piece_mask[tpid];
        if (piece_mask[tpid] == 0) {
            clear_piece_bitboards(tsq, tpid);
            board[tsq] = -1;
            piece_sq[tpid] = -1;
        } else {
            refresh_pyramid_shape_bits(tsq, tpid);
            new_st.hash ^= piece_zobrist(tsq, tpid, piece_mask[tpid]);
        }
    } else {
        clear_piece_bitboards(tsq, tpid);
        board[tsq] = -1;
        piece_sq[tpid] = -1;
        piece_mask[tpid] = 0;
        u.new_pyr_mask = 0;
    }

    new_st.cap_value[capturer] = static_cast<uint16_t>(new_st.cap_value[capturer] + eff.removed_value);
    new_st.cap_digits[capturer] = static_cast<uint16_t>(new_st.cap_digits[capturer] + eff.removed_digits);
    if (eff.removed_body) ++new_st.cap_bodies[capturer];
}

void Position::make_move(Move m, StateInfo& new_st) noexcept {
    make_move_cached(m, new_st, nullptr, -1);
}

void Position::make_move_cached(Move m, StateInfo& new_st, const MoveEffect* cached_effs, int cached_neff) noexcept {
    int side = side_to_move;
    new_st.hash = st->hash;
    new_st.no_capture_plies = st->no_capture_plies;
    new_st.plies_from_null = static_cast<int16_t>(st->plies_from_null < 32000 ? st->plies_from_null + 1 : 32000);
    new_st.ply = static_cast<int16_t>(st->ply < 32000 ? st->ply + 1 : 32000);
    new_st.cap_bodies[0] = st->cap_bodies[0];
    new_st.cap_bodies[1] = st->cap_bodies[1];
    new_st.cap_value[0] = st->cap_value[0];
    new_st.cap_value[1] = st->cap_value[1];
    new_st.cap_digits[0] = st->cap_digits[0];
    new_st.cap_digits[1] = st->cap_digits[1];
    new_st.num_captures = 0;
    new_st.last_move = m;
    new_st.moved_from = -1;
    new_st.moved_to = -1;
    new_st.moved_pid = -1;
    new_st.moved_pyr_mask = 0;
    new_st.prev = st;

    Action act = m.action();
    bool check_all_lines = false;
    int moved_to_sq = -1;

    if (act == ACT_MOVE || act == ACT_FLY) {
        int fsq = m.from_sq();
        int tsq = m.to_sq();
        int pid = board[fsq];
        assert(pid >= 0 && PIECE_SPECS[pid].color == side && board[tsq] == -1);

        MoveEffect effs_buf[MAX_CAPTURES_PER_MOVE];
        const MoveEffect* effs = effs_buf;
        int neff = 0;
        if (act == ACT_MOVE) {
            if (cached_effs != nullptr && cached_neff >= 0) {
#ifndef NDEBUG
                int check_neff = compute_move_effects(fsq, tsq, effs_buf);
                assert(check_neff == cached_neff);
                for (int ci = 0; ci < check_neff; ++ci) {
                    assert(effs_buf[ci].target_sq == cached_effs[ci].target_sq);
                    assert(effs_buf[ci].removed_layer == cached_effs[ci].removed_layer);
                    assert(effs_buf[ci].removed_value == cached_effs[ci].removed_value);
                }
#endif
                effs = cached_effs;
                neff = cached_neff;
            } else {
                neff = compute_move_effects(fsq, tsq, effs_buf);
            }
        }

        new_st.hash ^= piece_zobrist(fsq, pid, piece_mask[pid]);
        new_st.hash ^= piece_zobrist(tsq, pid, piece_mask[pid]);

        clear_piece_bitboards(fsq, pid);
        board[fsq] = -1;
        board[tsq] = static_cast<int8_t>(pid);
        piece_sq[pid] = static_cast<int8_t>(tsq);
        set_piece_bitboards(tsq, pid);

        new_st.moved_from = static_cast<int8_t>(fsq);
        new_st.moved_to = static_cast<int8_t>(tsq);
        new_st.moved_pid = static_cast<int8_t>(pid);
        new_st.moved_pyr_mask = piece_mask[pid];
        moved_to_sq = tsq;

        for (int i = 0; i < neff; ++i) {
            int tpid = board[effs[i].target_sq];
            if (tpid >= 0 && PIECE_SPECS[tpid].shape == SHAPE_PYRAMID
                && effs[i].removed_layer > 0
                && is_enemy_half(PIECE_SPECS[tpid].color, effs[i].target_sq)) {
                check_all_lines = true;
            }
            apply_effect_internal(effs[i], side, new_st);
        }
    } else {
        int tsq = m.to_sq();
        int tpid = board[tsq];
        assert(tpid >= 0 && PIECE_SPECS[tpid].color == other_color(side));
        int lidx1 = m.layer_idx_plus1();
        uint16_t layer_val = 0;
        uint8_t is_whole = 1;
        if (lidx1 > 0) {
            layer_val = PYR_LAYERS[PIECE_SPECS[tpid].color][lidx1 - 1].value;
            is_whole = 0;
            if (is_enemy_half(PIECE_SPECS[tpid].color, tsq)) check_all_lines = true;
        }
        MoveEffect eff = make_eff_from_match(
            tsq, tpid, piece_mask[tpid], static_cast<uint8_t>(m.cap_kind()),
            m.from_sq(), m.attacker2_sq(), layer_val, is_whole);
        apply_effect_internal(eff, side, new_st);
    }

    if (new_st.num_captures > 0) new_st.no_capture_plies = 0;
    else if (new_st.no_capture_plies < 32000) ++new_st.no_capture_plies;

    side_to_move = other_color(side);
    new_st.hash ^= ZOBRIST_SIDE_KEY;
    st = &new_st;

    st->outcome = evaluate_outcome(side, check_all_lines, moved_to_sq);
}

void Position::unmake_move() noexcept {
    const StateInfo* cur = st;
    int prev_side = other_color(side_to_move);

    for (int i = static_cast<int>(cur->num_captures) - 1; i >= 0; --i) {
        const CaptureUndo& u = cur->captures[i];
        int sq = u.sq;
        int pid = u.pid;
        if (board[sq] == pid) {
            // Was a peeled Pyramid still on square
            piece_mask[pid] = u.prev_pyr_mask;
            refresh_pyramid_shape_bits(sq, pid);
        } else {
            // Fully removed piece or last Pyramid layer
            board[sq] = static_cast<int8_t>(pid);
            piece_sq[pid] = static_cast<int8_t>(sq);
            piece_mask[pid] = u.prev_pyr_mask;
            set_piece_bitboards(sq, pid);
        }
    }

    if (cur->moved_from >= 0) {
        int fsq = cur->moved_from;
        int tsq = cur->moved_to;
        int pid = board[tsq];
        clear_piece_bitboards(tsq, pid);
        board[tsq] = -1;
        board[fsq] = static_cast<int8_t>(pid);
        piece_sq[pid] = static_cast<int8_t>(fsq);
        set_piece_bitboards(fsq, pid);
    }

    side_to_move = prev_side;
    st = const_cast<StateInfo*>(cur->prev);
}

void Position::make_null_move(StateInfo& new_st) noexcept {
    new_st.hash = st->hash ^ ZOBRIST_SIDE_KEY;
    new_st.no_capture_plies = static_cast<int16_t>(st->no_capture_plies < 32000 ? st->no_capture_plies + 1 : 32000);
    new_st.plies_from_null = 0;
    new_st.ply = static_cast<int16_t>(st->ply < 32000 ? st->ply + 1 : 32000);
    new_st.cap_bodies[0] = st->cap_bodies[0];
    new_st.cap_bodies[1] = st->cap_bodies[1];
    new_st.cap_value[0] = st->cap_value[0];
    new_st.cap_value[1] = st->cap_value[1];
    new_st.cap_digits[0] = st->cap_digits[0];
    new_st.cap_digits[1] = st->cap_digits[1];
    new_st.outcome = st->outcome;
    if (new_st.outcome.status == STATUS_ONGOING && new_st.no_capture_plies >= MAX_NO_CAPTURE_PLIES) {
        new_st.outcome = Outcome{STATUS_DRAW, -1, 4, 2, 0, {-1, -1, -1, -1}, 0};
    }
    new_st.last_move = MOVE_NONE;
    new_st.moved_from = -1;
    new_st.moved_to = -1;
    new_st.moved_pid = -1;
    new_st.moved_pyr_mask = 0;
    new_st.num_captures = 0;
    new_st.prev = st;
    side_to_move = other_color(side_to_move);
    st = &new_st;
}

void Position::unmake_null_move() noexcept {
    side_to_move = other_color(side_to_move);
    st = const_cast<StateInfo*>(st->prev);
}

int Position::repetition_count() const noexcept {
    int count = 1;
    uint64_t target = st->hash;
    int limit = std::min<int>(st->no_capture_plies, st->plies_from_null);
    const StateInfo* p = st->prev;
    int plies_back = 1;
    while (p != nullptr && plies_back <= limit) {
        if (plies_back % 2 == 0 && p->hash == target) ++count;
        p = p->prev;
        ++plies_back;
    }
    return count;
}

bool Position::check_proper_victory_on_line(int color, const HalfLine& hl, Outcome& out) const noexcept {
    Bitboard occ = occ_color[color] & hl.mask;
    if (occ.popcount() < 3) return false;

    struct Pt { int val; int sq; };
    Pt pts[8];
    int n = 0;
    while (occ) {
        int sq = occ.pop_lsb();
        pts[n++] = {piece_value(board[sq]), sq};
    }

    // Insertion sort by (val, sq)
    for (int i = 1; i < n; ++i) {
        Pt k = pts[i];
        int j = i - 1;
        while (j >= 0 && (pts[j].val > k.val || (pts[j].val == k.val && pts[j].sq > k.sq))) {
            pts[j + 1] = pts[j];
            --j;
        }
        pts[j + 1] = k;
    }

    int best_tier = (out.status == STATUS_WIN && out.category == 1) ? out.tier : 0;
    bool found_any = false;

    if (n >= 4) {
        for (int i = 0; i < n - 3; ++i) {
            for (int j = i + 1; j < n - 2; ++j) {
                if (pts[j].val <= pts[i].val) continue;
                for (int k = j + 1; k < n - 1; ++k) {
                    if (pts[k].val <= pts[j].val) continue;
                    for (int m = k + 1; m < n; ++m) {
                        if (pts[m].val <= pts[k].val) continue;
                        int v0 = pts[i].val, v1 = pts[j].val, v2 = pts[k].val, v3 = pts[m].val;
                        int pm = triad_prog_mask(v0, v1, v2)
                               | triad_prog_mask(v0, v1, v3)
                               | triad_prog_mask(v0, v2, v3)
                               | triad_prog_mask(v1, v2, v3);
                        if (v0 * v3 == v1 * v2) pm |= 2;
                        int tc = popcnt64(static_cast<uint64_t>(pm));
                        if (tc >= 3 && best_tier < 3) {
                            best_tier = 3;
                            out = Outcome{STATUS_WIN, static_cast<int8_t>(color), 1, 3, static_cast<uint8_t>(pm),
                                          {static_cast<int8_t>(pts[i].sq), static_cast<int8_t>(pts[j].sq),
                                           static_cast<int8_t>(pts[k].sq), static_cast<int8_t>(pts[m].sq)}, 4};
                            found_any = true;
                        } else if (tc == 2 && best_tier < 2) {
                            best_tier = 2;
                            out = Outcome{STATUS_WIN, static_cast<int8_t>(color), 1, 2, static_cast<uint8_t>(pm),
                                          {static_cast<int8_t>(pts[i].sq), static_cast<int8_t>(pts[j].sq),
                                           static_cast<int8_t>(pts[k].sq), static_cast<int8_t>(pts[m].sq)}, 4};
                            found_any = true;
                        }
                    }
                }
            }
        }
    }

    if (best_tier < 1) {
        for (int i = 0; i < n - 2; ++i) {
            for (int j = i + 1; j < n - 1; ++j) {
                if (pts[j].val <= pts[i].val) continue;
                for (int k = j + 1; k < n; ++k) {
                    if (pts[k].val <= pts[j].val) continue;
                    int pm = triad_prog_mask(pts[i].val, pts[j].val, pts[k].val);
                    if (pm) {
                        out = Outcome{STATUS_WIN, static_cast<int8_t>(color), 1, 1, static_cast<uint8_t>(pm),
                                      {static_cast<int8_t>(pts[i].sq), static_cast<int8_t>(pts[j].sq),
                                       static_cast<int8_t>(pts[k].sq), -1}, 3};
                        return true;
                    }
                }
            }
        }
    }
    return found_any;
}

bool Position::find_best_proper_victory(int color, Outcome& out) const noexcept {
    if (enemy_half_count[color] < 3) return false;
    int half = (color == WHITE) ? 1 : 0;
    out = Outcome{};
    bool hit = false;
    for (int i = 0; i < 38; ++i) {
        if (check_proper_victory_on_line(color, HALF_LINES[half][i], out)) {
            hit = true;
            if (out.tier == 3) return true;
        }
    }
    return hit;
}

Outcome Position::evaluate_outcome(int last_mover, bool check_lines_all, int moved_to_sq) const noexcept {
    int order[2] = {last_mover, other_color(last_mover)};

    // 1. Proper Victory
    if (check_lines_all) {
        for (int c : order) {
            Outcome pv{};
            if (find_best_proper_victory(c, pv)) return pv;
        }
    } else if (moved_to_sq >= 0 && is_enemy_half(last_mover, moved_to_sq) && enemy_half_count[last_mover] >= 3) {
        int half = (last_mover == WHITE) ? 1 : 0;
        Outcome pv{};
        bool hit = false;
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[moved_to_sq][k];
            if (li != 0xFF) {
                if (check_proper_victory_on_line(last_mover, HALF_LINES[half][li], pv)) {
                    hit = true;
                    if (pv.tier == 3) break;
                }
            }
        }
        if (hit) return pv;
    }

    // 2. Common Victories (canonical standard: Bodies >= 8 or Goods >= 500)
    for (int c : order) {
        if (st->cap_bodies[c] >= 8) {
            return Outcome{STATUS_WIN, static_cast<int8_t>(c), 2, 1, 0, {-1, -1, -1, -1}, 0};
        }
        if (st->cap_value[c] >= 500) {
            return Outcome{STATUS_WIN, static_cast<int8_t>(c), 2, 2, 0, {-1, -1, -1, -1}, 0};
        }
    }

    // 3. Draws
    if (repetition_count() >= 3) {
        return Outcome{STATUS_DRAW, -1, 4, 1, 0, {-1, -1, -1, -1}, 0};
    }
    if (st->no_capture_plies >= MAX_NO_CAPTURE_PLIES) {
        return Outcome{STATUS_DRAW, -1, 4, 2, 0, {-1, -1, -1, -1}, 0};
    }

    // 4. Immobilization / no legal move -> side to move loses
    if (!has_any_legal_move(*this)) {
        return Outcome{STATUS_WIN, static_cast<int8_t>(other_color(side_to_move)), 3, 1, 0, {-1, -1, -1, -1}, 0};
    }
    return Outcome{};
}

std::string Position::move_to_notation(Move m) const {
    if (m.is_none()) return "none";
    Action act = m.action();
    if (act == ACT_FLY) {
        return sq_to_str(m.from_sq()) + "~" + sq_to_str(m.to_sq());
    }
    if (act == ACT_MOVE) {
        std::string s = sq_to_str(m.from_sq()) + "-" + sq_to_str(m.to_sq());
        MoveEffect effs[MAX_CAPTURES_PER_MOVE];
        int neff = compute_move_effects(m.from_sq(), m.to_sq(), effs);
        if (neff > 0) {
            s.push_back('x');
            for (int i = 0; i < neff; ++i) {
                if (i > 0) s.push_back(',');
                s += sq_to_str(effs[i].target_sq);
                if (effs[i].removed_layer > 0) {
                    s.push_back('/');
                    s += std::to_string(effs[i].removed_layer);
                }
            }
        }
        return s;
    }
    // ACT_CAPTURE
    static constexpr char KCH[6] = {'?', 'M', 'A', 'E', 'B', 'S'};
    CapKind ck = m.cap_kind();
    int tsq = m.to_sq();
    int tpid = board[tsq];
    std::string lsuf;
    int lidx1 = m.layer_idx_plus1();
    if (lidx1 > 0 && tpid >= 0) {
        int col = PIECE_SPECS[tpid].color;
        if (lidx1 <= PYR_LAYER_COUNT[col]) {
            int lv = PYR_LAYERS[col][lidx1 - 1].value;
            lsuf = ":" + std::to_string(lv);
        }
    }
    if (ck == CAP_SIEGE) return "x" + sq_to_str(tsq) + ":S";
    if (ck == CAP_AMBUSCADE) {
        return "x" + sq_to_str(m.from_sq()) + "+" + sq_to_str(m.attacker2_sq())
               + "@" + sq_to_str(tsq) + ":B" + lsuf;
    }
    char kch = (static_cast<unsigned>(ck) < 6) ? KCH[ck] : '?';
    return "x" + sq_to_str(m.from_sq()) + "@" + sq_to_str(tsq) + ":" + kch + lsuf;
}

std::string Position::to_rfn() const {
    static constexpr char SH_UP[4] = {'C', 'T', 'S', 'P'};
    static constexpr char SH_LO[4] = {'c', 't', 's', 'p'};
    std::ostringstream oss;

    for (int r = RANKS - 1; r >= 0; --r) {
        if (r < RANKS - 1) oss << '/';
        int empty_run = 0;
        bool first_tok = true;
        auto emit_comma = [&]() {
            if (!first_tok) oss << ',';
            first_tok = false;
        };
        for (int f = 0; f < FILES; ++f) {
            int pid = board[make_sq(f, r)];
            if (pid < 0) {
                ++empty_run;
                continue;
            }
            if (empty_run > 0) {
                emit_comma();
                oss << empty_run;
                empty_run = 0;
            }
            emit_comma();
            const auto& ps = PIECE_SPECS[pid];
            oss << (ps.color == WHITE ? SH_UP[ps.shape] : SH_LO[ps.shape]);
            if (ps.shape == SHAPE_PYRAMID) {
                uint8_t mask = piece_mask[pid];
                oss << PYR_TOTAL[ps.color][mask] << '[';
                bool first_l = true;
                for (int i = 0; i < PYR_LAYER_COUNT[ps.color]; ++i) {
                    if ((mask >> i) & 1) {
                        if (!first_l) oss << '.';
                        first_l = false;
                        oss << PYR_LAYERS[ps.color][i].value;
                    }
                }
                oss << ']';
            } else {
                oss << ps.value;
                if (pid == 6 || pid == 33) oss << 'b';
            }
        }
        if (empty_run > 0) {
            emit_comma();
            oss << empty_run;
        }
    }

    oss << ' ' << (side_to_move == WHITE ? 'w' : 'b')
        << ' ' << static_cast<int>(st->cap_bodies[0]) << '/' << st->cap_value[0] << '/' << st->cap_digits[0]
        << ' ' << static_cast<int>(st->cap_bodies[1]) << '/' << st->cap_value[1] << '/' << st->cap_digits[1]
        << ' ' << st->no_capture_plies
        << ' ' << st->ply
        << " std";
    return oss.str();
}

static inline bool parse_uint_strict(const std::string& s, int max_val, int& out, bool allow_leading_zero = true) noexcept {
    if (s.empty()) return false;
    if (!allow_leading_zero && s.size() > 1 && s[0] == '0') return false;
    int val = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        int d = c - '0';
        if (val > (max_val - d) / 10) return false;
        val = val * 10 + d;
    }
    out = val;
    return true;
}

static inline bool split_strict(const std::string& s, char sep, std::vector<std::string>& out) {
    out.clear();
    if (s.empty()) return false;
    size_t start = 0;
    while (true) {
        size_t pos = s.find(sep, start);
        if (pos == std::string::npos) {
            std::string part = s.substr(start);
            if (part.empty()) return false;
            out.push_back(std::move(part));
            return true;
        }
        if (pos == start) return false;
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
}

bool Position::set_rfn(const std::string& rfn, StateInfo& root_st) {
    std::istringstream iss(rfn);
    std::string board_s, side_s, wt_s, bt_s, quiet_s, ply_s, mode_s, extra;
    if (!(iss >> board_s >> side_s >> wt_s >> bt_s >> quiet_s >> ply_s >> mode_s)) return false;
    if (iss >> extra) return false;
    if (side_s != "w" && side_s != "b") return false;
    if (mode_s != "std") return false; // C++ engine implements canonical standard (std) rules only
    int quiet = 0, ply = 0;
    if (!parse_uint_strict(quiet_s, 32000, quiet)) return false;
    if (!parse_uint_strict(ply_s, 32000, ply)) return false;

    auto parse_tally = [](const std::string& s, int& b, int& v, int& d) -> bool {
        std::vector<std::string> parts;
        if (!split_strict(s, '/', parts) || parts.size() != 3) return false;
        return parse_uint_strict(parts[0], 24, b)
            && parse_uint_strict(parts[1], 1752, v)
            && parse_uint_strict(parts[2], 100, d);
    };
    int wb = 0, wv = 0, wd = 0, bb = 0, bv = 0, bd = 0;
    if (!parse_tally(wt_s, wb, wv, wd) || !parse_tally(bt_s, bb, bv, bd)) return false;

    std::vector<std::string> rank_tokens;
    if (!split_strict(board_s, '/', rank_tokens) || rank_tokens.size() != RANKS) return false;

    int side = (side_s == "w") ? WHITE : BLACK;
    Position tmp;
    StateInfo tmp_st{};
    tmp.set_empty(tmp_st, side);
    bool used[NUM_PIECES] = {};

    std::vector<std::string> cell_tokens;
    std::vector<std::string> layer_tokens;

    for (int r_idx = 0; r_idx < RANKS; ++r_idx) {
        int r = RANKS - 1 - r_idx;
        if (!split_strict(rank_tokens[r_idx], ',', cell_tokens)) return false;
        int f = 0;
        for (const std::string& tok : cell_tokens) {
            if (tok.size() == 1 && tok[0] >= '1' && tok[0] <= '8') {
                f += (tok[0] - '0');
                if (f > FILES) return false;
                continue;
            }
            if (f >= FILES || tok.size() < 2) return false;
            char ch = tok[0];
            int color = -1;
            int shape = -1;
            switch (ch) {
                case 'C': color = WHITE; shape = SHAPE_CIRCLE; break;
                case 'T': color = WHITE; shape = SHAPE_TRIANGLE; break;
                case 'S': color = WHITE; shape = SHAPE_SQUARE; break;
                case 'P': color = WHITE; shape = SHAPE_PYRAMID; break;
                case 'c': color = BLACK; shape = SHAPE_CIRCLE; break;
                case 't': color = BLACK; shape = SHAPE_TRIANGLE; break;
                case 's': color = BLACK; shape = SHAPE_SQUARE; break;
                case 'p': color = BLACK; shape = SHAPE_PYRAMID; break;
                default: return false;
            }

            if (shape == SHAPE_PYRAMID) {
                size_t lb = tok.find('[');
                size_t rb = tok.find(']');
                if (lb == std::string::npos || rb == std::string::npos) return false;
                if (lb < 2 || rb != tok.size() - 1 || rb <= lb + 1) return false;
                if (tok.find('[', lb + 1) != std::string::npos) return false;
                int claimed = 0;
                if (!parse_uint_strict(tok.substr(1, lb - 1), 190, claimed, false) || claimed <= 0) return false;
                std::string inside = tok.substr(lb + 1, rb - lb - 1);
                if (!split_strict(inside, '.', layer_tokens)) return false;
                uint8_t mask = 0;
                int sum = 0;
                for (const std::string& ltok : layer_tokens) {
                    int lv = 0;
                    if (!parse_uint_strict(ltok, 64, lv, false) || lv <= 0) return false;
                    int found_idx = -1;
                    for (int i = 0; i < PYR_LAYER_COUNT[color]; ++i) {
                        if (PYR_LAYERS[color][i].value == lv) {
                            found_idx = i;
                            break;
                        }
                    }
                    if (found_idx < 0) return false;
                    uint8_t bit = static_cast<uint8_t>(1u << found_idx);
                    if (mask & bit) return false; // reject duplicate layer
                    mask |= bit;
                    sum += lv;
                }
                if (mask == 0 || sum != claimed) return false;
                int pid = (color == WHITE) ? 13 : 43;
                if (used[pid]) return false;
                used[pid] = true;
                tmp.place_piece(make_sq(f, r), pid, mask);
            } else {
                bool twin_b = (tok.back() == 'b');
                std::string val_str = twin_b ? tok.substr(1, tok.size() - 2) : tok.substr(1);
                int val = 0;
                if (!parse_uint_strict(val_str, 361, val, false) || val <= 0) return false;
                int chosen = -1;
                int match_count = 0;
                for (int pid = 0; pid < NUM_PIECES; ++pid) {
                    const auto& ps = PIECE_SPECS[pid];
                    if (ps.color == color && ps.shape == shape && ps.value == val) {
                        if (twin_b) {
                            if (match_count == 1) chosen = pid;
                        } else if (chosen < 0 && !used[pid]) {
                            chosen = pid;
                        }
                        ++match_count;
                    }
                }
                if (twin_b && match_count < 2) return false;
                if (chosen < 0 || used[chosen]) return false;
                used[chosen] = true;
                tmp.place_piece(make_sq(f, r), chosen);
            }
            ++f;
        }
        if (f != FILES) return false;
    }

    tmp.finalize_setup(tmp_st, side, wb, wv, wd, bb, bv, bd, quiet);
    tmp_st.ply = static_cast<int16_t>(ply);

    *this = tmp;
    root_st = tmp_st;
    st = &root_st;
    return true;
}

std::string Position::to_ascii() const {
    std::ostringstream oss;
    static constexpr char SHC[4] = {'C', 'T', 'S', 'P'};
    for (int r = RANKS - 1; r >= 0; --r) {
        oss << (r + 1 < 10 ? " " : "") << (r + 1) << "|";
        for (int f = 0; f < FILES; ++f) {
            int pid = board[make_sq(f, r)];
            if (pid < 0) {
                oss << "    . ";
            } else {
                const auto& ps = PIECE_SPECS[pid];
                std::string lbl;
                lbl.push_back(ps.color == WHITE ? 'W' : 'B');
                lbl.push_back(SHC[ps.shape]);
                lbl += std::to_string(piece_value(pid));
                while (lbl.size() < 5) lbl = " " + lbl;
                oss << lbl << ' ';
            }
        }
        oss << '\n';
        if (r == 8) oss << "  +------------------------------------------------\n";
    }
    oss << "     a     b     c     d     e     f     g     h\n";
    return oss.str();
}

} // namespace rith
