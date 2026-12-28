#include "eval.h"
#include "movegen.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace rith {

int body_score(int bodies, const EvalParams& p) noexcept {
    if (bodies <= 0) return 0;
    if (bodies >= 8) return p.body_score[8];
    return p.body_score[bodies];
}

int goods_score(int g, const EvalParams& p) noexcept {
    if (g >= 500) return 25000;
    if (g <= 0) return 0;
    int s = (g * p.goods_lin_x100) / 100 + (g * g * p.goods_quad_num) / 14000;
    return s > 24999 ? 24999 : (s < 0 ? 0 : s);
}

int max_enemy_piece_value(const Position& pos, int color) noexcept {
    int max_v = 0;
    Bitboard occ = pos.occ_color[color];
    while (occ) {
        int sq = occ.pop_lsb();
        int v = pos.piece_value(pos.board[sq]);
        if (v > max_v) max_v = v;
    }
    return max_v;
}

static inline int progression_versatility(int val, const EvalParams& p) noexcept {
    if (val <= 12) return p.vers_le12;
    if (val <= 25) return p.vers_le25;
    if (val <= 49) return p.vers_le49;
    if (val <= 81) return p.vers_le81;
    return p.vers_gt81;
}

static inline int piece_utility(int shape, int val, uint8_t pyr_mask, int color, const EvalParams& p) noexcept {
    if (shape == SHAPE_PYRAMID) {
        int layers = PYR_POPCNT[pyr_mask];
        if (layers == 0) return 0;
        uint8_t sm = PYR_SHAPE_MASK[color][pyr_mask];
        int shapes = popcnt64(static_cast<uint64_t>(sm));
        int full_layers = PYR_LAYER_COUNT[color];
        int layer_val = (layers * p.pyr_layer_scale) / full_layers;
        int fortress = (color == BLACK && layers == full_layers) ? p.pyr_black_fortress : 0;
        return p.pyr_base + layer_val + shapes * p.pyr_shape_bonus + fortress;
    }
    if (shape == SHAPE_SQUARE) {
        return (val == 153) ? p.ws153_val : p.square_val;
    }
    if (shape == SHAPE_TRIANGLE) return p.triangle_val;
    return p.circle_val;
}

bool has_any_stationary_threat(const Position& pos, int color) noexcept {
    int enemy = other_color(color);
    Bitboard enemies = pos.occ_color[enemy];
    while (enemies) {
        int tsq = enemies.pop_lsb();
        if (pos.is_besieged(tsq, color)) return true;
        int tpid = pos.board[tsq];
        uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];

        // Orthogonal rays (Assault / Eruption)
        int d = 0;
        auto check_ray = [&](int asq) noexcept -> bool {
            if (asq < 0 || d < 2 || !pos.occ_color[color].test(asq)) return false;
            int av[7];
            int na = pos.active_values(pos.board[asq], av);
            for (int k = 0; k < na; ++k) {
                if (pos.matching_values(tpid, av[k] * d, mval, mwh, mli) > 0) return true;
                if (av[k] % d == 0 && pos.matching_values(tpid, av[k] / d, mval, mwh, mli) > 0) return true;
            }
            return false;
        };
        if (check_ray(first_north(tsq, pos.occ_all, d))) return true;
        if (check_ray(first_south(tsq, pos.occ_all, d))) return true;
        if (check_ray(first_east(tsq, pos.occ_all, d))) return true;
        if (check_ray(first_west(tsq, pos.occ_all, d))) return true;

        // Meeting / Ambuscade
        Bitboard reach = pos.attackers_reaching_normal(tsq, color);
        if (!reach) continue;
        int rsq[16], nr = 0;
        while (reach && nr < 16) rsq[nr++] = reach.pop_lsb();
        for (int i = 0; i < nr; ++i) {
            int v1[7], n1 = pos.active_values(pos.board[rsq[i]], v1);
            for (int k = 0; k < n1; ++k)
                if (pos.matching_values(tpid, v1[k], mval, mwh, mli) > 0) return true;
            for (int j = i + 1; j < nr; ++j) {
                int v2[7], n2 = pos.active_values(pos.board[rsq[j]], v2);
                for (int p = 0; p < n1; ++p) {
                    for (int q = 0; q < n2; ++q) {
                        if (pos.matching_values(tpid, v1[p] + v2[q], mval, mwh, mli) > 0) return true;
                        int diff = v1[p] > v2[q] ? (v1[p] - v2[q]) : (v2[q] - v1[p]);
                        if (diff > 0 && pos.matching_values(tpid, diff, mval, mwh, mli) > 0) return true;
                    }
                }
            }
        }
    }
    return false;
}

bool is_moved_piece_hanging(const Position& pos, int from_sq, int to_sq, int* out_max_loss) noexcept {
    int pid = pos.board[from_sq];
    if (pid < 0) return false;
    int mover = PIECE_SPECS[pid].color;
    int opp = other_color(mover);
    int full_val = pos.piece_value(pid);

    Bitboard occ_after = pos.occ_all;
    occ_after.clear(from_sq);
    occ_after.set(to_sq);

    // 1. Siege danger at to_sq
    Bitboard adj = ORTH1_MASK[to_sq];
    if ((pos.occ_color[opp] & adj) == adj) {
        if (out_max_loss) *out_max_loss = full_val;
        return true;
    }

    int max_loss = 0;
    auto note_val = [&](int v) noexcept {
        if (v > max_loss) max_loss = v;
    };

    // 2. Ray check (Assault / Eruption against the moved piece on to_sq)
    uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
    const Bitboard opp_occ = pos.occ_color[opp];
    const bool is_pyr = (PIECE_SPECS[pid].shape == SHAPE_PYRAMID);
    const int pval = PIECE_SPECS[pid].value;
    auto check_match = [&](int cand) noexcept {
        if (!is_pyr) {
            if (cand == pval) note_val(pval);
            return;
        }
        int nm = pos.matching_values(pid, cand, mval, mwh, mli);
        for (int t = 0; t < nm; ++t) note_val(mval[t]);
    };

    int d = 0;
    auto check_ray = [&](int asq) noexcept -> bool {
        if (asq < 0 || d < 2 || !opp_occ.test(asq)) return false;
        int apid = pos.board[asq];
        if (PIECE_SPECS[apid].shape != SHAPE_PYRAMID) {
            int av = PIECE_SPECS[apid].value;
            check_match(av * d);
            if (av % d == 0) check_match(av / d);
        } else {
            int av[7], na = pos.active_values(apid, av);
            for (int k = 0; k < na; ++k) {
                check_match(av[k] * d);
                if (av[k] % d == 0) check_match(av[k] / d);
            }
        }
        return max_loss > 0;
    };
    check_ray(first_north(to_sq, occ_after, d));
    check_ray(first_south(to_sq, occ_after, d));
    check_ray(first_east(to_sq, occ_after, d));
    check_ray(first_west(to_sq, occ_after, d));

    // 3. Normal reachers (Meeting / Ambuscade against moved piece on to_sq)
    Bitboard reach = DIAG1_MASK[to_sq] & pos.by_shape[opp][SHAPE_CIRCLE];
    Bitboard tri = pos.by_shape[opp][SHAPE_TRIANGLE];
    if ((ORTH2_MASK[to_sq] & tri).any()) {
        int cnt = ORTH2_COUNT[to_sq];
        for (int i = 0; i < cnt; ++i) {
            int dst = ORTH2_DEST[to_sq][i];
            if (tri.test(dst) && !occ_after.test(ORTH2_MID[to_sq][i])) reach.set(dst);
        }
    }
    Bitboard sqb = pos.by_shape[opp][SHAPE_SQUARE];
    if ((ORTH3_MASK[to_sq] & sqb).any()) {
        int cnt = ORTH3_COUNT[to_sq];
        for (int i = 0; i < cnt; ++i) {
            int dst = ORTH3_DEST[to_sq][i];
            if (sqb.test(dst) && !occ_after.test(ORTH3_MID1[to_sq][i]) && !occ_after.test(ORTH3_MID2[to_sq][i])) {
                reach.set(dst);
            }
        }
    }
    if (reach) {
        int rsq[16], nr = 0;
        while (reach && nr < 16) rsq[nr++] = reach.pop_lsb();
        for (int i = 0; i < nr; ++i) {
            int v1[7], n1 = pos.active_values(pos.board[rsq[i]], v1);
            for (int k = 0; k < n1; ++k) check_match(v1[k]);
            for (int j = i + 1; j < nr; ++j) {
                int v2[7], n2 = pos.active_values(pos.board[rsq[j]], v2);
                for (int p = 0; p < n1; ++p) {
                    for (int q = 0; q < n2; ++q) {
                        check_match(v1[p] + v2[q]);
                        int diff = v1[p] > v2[q] ? (v1[p] - v2[q]) : (v2[q] - v1[p]);
                        if (diff > 0) check_match(diff);
                    }
                }
            }
        }
    }

    if (out_max_loss) *out_max_loss = max_loss;
    return max_loss > 0;
}

static inline int is_exact_sqrt(int prod) noexcept {
    int r = static_cast<int>(std::sqrt(static_cast<double>(prod)) + 0.5);
    return (r * r == prod) ? r : 0;
}

static inline int gather_triad_completions(int a, int b, const uint8_t alive_val[362],
                                           int out_vals[9], int out_bonus[9],
                                           const EvalParams& p) noexcept {
    if (a <= 0 || b <= 0 || a >= b) return 0;
    int d = b - a;
    int n = 0;

    // Arithmetic
    if (b + d <= 361 && alive_val[b + d]) { out_vals[n] = b + d; out_bonus[n++] = p.triad_ap_ext; }
    if (a - d >= 1 && alive_val[a - d])   { out_vals[n] = a - d; out_bonus[n++] = p.triad_ap_ext; }
    if (((a + b) & 1) == 0) {
        int mid = (a + b) >> 1;
        if (mid > a && mid < b && alive_val[mid]) { out_vals[n] = mid; out_bonus[n++] = p.triad_ap_mid; }
    }

    // Geometric
    int bb = b * b;
    if (bb % a == 0) {
        int c = bb / a;
        if (c > b && c <= 361 && alive_val[c]) { out_vals[n] = c; out_bonus[n++] = p.triad_gp_ext; }
    }
    int aa = a * a;
    if (aa % b == 0) {
        int c = aa / b;
        if (c >= 1 && c < a && alive_val[c]) { out_vals[n] = c; out_bonus[n++] = p.triad_gp_ext; }
    }
    int r = is_exact_sqrt(a * b);
    if (r > a && r < b && r <= 361 && alive_val[r]) { out_vals[n] = r; out_bonus[n++] = p.triad_gp_mid; }

    // Harmonic
    int ab = a * b;
    int den1 = 2 * a - b;
    if (den1 > 0 && ab % den1 == 0) {
        int c = ab / den1;
        if (c >= 1 && c <= 361 && c != a && c != b && alive_val[c]) { out_vals[n] = c; out_bonus[n++] = p.triad_hp_ext; }
    }
    int den2 = 2 * b - a;
    if (den2 > 0 && ab % den2 == 0) {
        int c = ab / den2;
        if (c >= 1 && c <= 361 && c != a && c != b && alive_val[c]) { out_vals[n] = c; out_bonus[n++] = p.triad_hp_ext; }
    }
    int two_ab = 2 * ab;
    if (two_ab % (a + b) == 0) {
        int c = two_ab / (a + b);
        if (c > a && c < b && c <= 361 && alive_val[c]) { out_vals[n] = c; out_bonus[n++] = p.triad_hp_mid; }
    }
    return n;
}

static inline int missing_triad_score(int a, int b, const uint8_t alive_val[362], const EvalParams& p) noexcept {
    int vals[9], bonuses[9];
    int n = gather_triad_completions(a, b, alive_val, vals, bonuses, p);
    int bonus = 0;
    for (int i = 0; i < n; ++i) bonus += bonuses[i];
    return bonus > p.triad_pair_cap ? p.triad_pair_cap : bonus;
}

static int eval_progression_race(const Position& pos, int color, const EvalParams& p) noexcept {
    uint8_t alive_val[362] = {};
    Bitboard mine = pos.occ_color[color];
    int score = 0;

    while (mine) {
        int sq = mine.pop_lsb();
        int pid = pos.board[sq];
        int val = pos.piece_value(pid);
        if (val >= 1 && val <= 361) alive_val[val] = 1;

        int r = sq_rank(sq);
        int adv = (color == WHITE) ? r : (15 - r);
        int vers = progression_versatility(val, p);

        if (is_enemy_half(color, sq)) {
            score += p.eh_base + vers * p.eh_vers_mult + (adv - 8) * p.eh_adv_mult;
        } else {
            score += (adv * vers * p.home_adv_vers_num) / 1200;
        }
    }

    if (pos.enemy_half_count[color] < 2) return score;

    int half = (color == WHITE) ? 1 : 0;
    Bitboard eh_occ = pos.occ_color[color] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);
    uint64_t touched = 0;
    Bitboard tmp = eh_occ;
    while (tmp) {
        int sq = tmp.pop_lsb();
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) touched |= (1ULL << li);
        }
    }
    while (touched) {
        int li = lsb64(touched);
        touched &= touched - 1;
        Bitboard on_line = eh_occ & HALF_LINES[half][li].mask;
        if (on_line.popcount() < 2) continue;
        int vals[8], n = 0;
        while (on_line) vals[n++] = pos.piece_value(pos.board[on_line.pop_lsb()]);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int a = vals[i], b = vals[j];
                if (a <= 0 || b <= 0 || a == b) continue;
                if (a > b) std::swap(a, b);
                score += missing_triad_score(a, b, alive_val, p);
            }
        }
    }
    return score;
}

int count_progression_threats(const Position& pos, int color) noexcept {
    if (pos.enemy_half_count[color] < 2) return 0;
    uint8_t alive_val[362] = {};
    Bitboard mine = pos.occ_color[color];
    while (mine) {
        int val = pos.piece_value(pos.board[mine.pop_lsb()]);
        if (val >= 1 && val <= 361) alive_val[val] = 1;
    }
    int threats = 0;
    int half = (color == WHITE) ? 1 : 0;
    Bitboard eh_occ = pos.occ_color[color] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);
    uint64_t touched = 0;
    Bitboard tmp = eh_occ;
    while (tmp) {
        int sq = tmp.pop_lsb();
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) touched |= (1ULL << li);
        }
    }
    while (touched) {
        int li = lsb64(touched);
        touched &= touched - 1;
        Bitboard on_line = eh_occ & HALF_LINES[half][li].mask;
        if (on_line.popcount() < 2) continue;
        int vals[8], n = 0;
        while (on_line) vals[n++] = pos.piece_value(pos.board[on_line.pop_lsb()]);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int a = vals[i], b = vals[j];
                if (a <= 0 || b <= 0 || a == b) continue;
                if (a > b) std::swap(a, b);
                if (missing_triad_score(a, b, alive_val, ORIG_EVAL_PARAMS) > 0) ++threats;
            }
        }
    }
    return threats;
}

bool has_progression_threat(const Position& pos, int color) noexcept {
    if (pos.enemy_half_count[color] < 2) return false;
    uint8_t alive_val[362] = {};
    Bitboard mine = pos.occ_color[color];
    while (mine) {
        int val = pos.piece_value(pos.board[mine.pop_lsb()]);
        if (val >= 1 && val <= 361) alive_val[val] = 1;
    }
    int half = (color == WHITE) ? 1 : 0;
    Bitboard eh_occ = pos.occ_color[color] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);
    uint64_t touched = 0;
    Bitboard tmp = eh_occ;
    while (tmp) {
        int sq = tmp.pop_lsb();
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) touched |= (1ULL << li);
        }
    }
    while (touched) {
        int li = lsb64(touched);
        touched &= touched - 1;
        Bitboard on_line = eh_occ & HALF_LINES[half][li].mask;
        if (on_line.popcount() < 2) continue;
        int vals[8], n = 0;
        while (on_line) vals[n++] = pos.piece_value(pos.board[on_line.pop_lsb()]);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int a = vals[i], b = vals[j];
                if (a <= 0 || b <= 0 || a == b) continue;
                if (a > b) std::swap(a, b);
                if (missing_triad_score(a, b, alive_val, ORIG_EVAL_PARAMS) > 0) return true;
            }
        }
    }
    return false;
}

static inline Move reach_move_1ply(const Position& pos, int from_sq, int to_sq) noexcept {
    if (pos.occ_all.test(to_sq)) return MOVE_NONE;
    uint8_t sm = pos.shape_mask_of(pos.board[from_sq]);
    if ((sm & 1) && DIAG1_MASK[from_sq].test(to_sq)) return Move::make_move(from_sq, to_sq);
    if (sm & 2) {
        if (ORTH2_MASK[from_sq].test(to_sq)) {
            int cnt = ORTH2_COUNT[from_sq];
            for (int i = 0; i < cnt; ++i) {
                if (ORTH2_DEST[from_sq][i] == to_sq) {
                    return !pos.occ_all.test(ORTH2_MID[from_sq][i]) ? Move::make_move(from_sq, to_sq) : MOVE_NONE;
                }
            }
        }
        if (FLY_TRI_MASK[from_sq].test(to_sq)) return Move::make_fly(from_sq, to_sq);
    }
    if (sm & 4) {
        if (ORTH3_MASK[from_sq].test(to_sq)) {
            int cnt = ORTH3_COUNT[from_sq];
            for (int i = 0; i < cnt; ++i) {
                if (ORTH3_DEST[from_sq][i] == to_sq) {
                    return (!pos.occ_all.test(ORTH3_MID1[from_sq][i]) && !pos.occ_all.test(ORTH3_MID2[from_sq][i]))
                        ? Move::make_move(from_sq, to_sq) : MOVE_NONE;
                }
            }
        }
        if (FLY_SQ_MASK[from_sq].test(to_sq)) return Move::make_fly(from_sq, to_sq);
    }
    return MOVE_NONE;
}

static inline Move try_complete_on_line(const Position& pos, int color, const HalfLine& hl,
                                        Bitboard on_line, int target_val) noexcept {
    if (target_val < 1 || target_val > 361) return MOVE_NONE;
    Bitboard empty_line = hl.mask & ~pos.occ_all;
    if (!empty_line) return MOVE_NONE;

    Bitboard mine = pos.occ_color[color] & ~on_line;
    while (mine) {
        int fsq = mine.pop_lsb();
        int pid = pos.board[fsq];
        if (pos.piece_value(pid) != target_val) continue;
        Bitboard cand_dst = empty_line;
        while (cand_dst) {
            int tsq = cand_dst.pop_lsb();
            Move mv = reach_move_1ply(pos, fsq, tsq);
            if (mv) return mv;
        }
    }
    return MOVE_NONE;
}

Move find_immediate_proper_win(const Position& pos, int color) noexcept {
    if (pos.enemy_half_count[color] < 2) return MOVE_NONE;
    int half = (color == WHITE) ? 1 : 0;
    Bitboard eh_occ = pos.occ_color[color] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);

    uint8_t alive_val[362] = {};
    Bitboard mine = pos.occ_color[color];
    while (mine) {
        int v = pos.piece_value(pos.board[mine.pop_lsb()]);
        if (v >= 1 && v <= 361) alive_val[v] = 1;
    }

    uint64_t touched = 0;
    Bitboard tmp = eh_occ;
    while (tmp) {
        int sq = tmp.pop_lsb();
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) touched |= (1ULL << li);
        }
    }

    while (touched) {
        int li = lsb64(touched);
        touched &= touched - 1;
        const HalfLine& hl = HALF_LINES[half][li];
        Bitboard on_line = eh_occ & hl.mask;
        if (on_line.popcount() < 2) continue;
        int vals[8], n = 0;
        Bitboard oc = on_line;
        while (oc) vals[n++] = pos.piece_value(pos.board[oc.pop_lsb()]);

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int a = vals[i], b = vals[j];
                if (a <= 0 || b <= 0 || a == b) continue;
                if (a > b) std::swap(a, b);
                int cands[9], bonuses[9];
                int nc = gather_triad_completions(a, b, alive_val, cands, bonuses, ORIG_EVAL_PARAMS);
                for (int k = 0; k < nc; ++k) {
                    Move wm = try_complete_on_line(pos, color, hl, on_line, cands[k]);
                    if (wm) return wm;
                }
            }
        }
    }
    return MOVE_NONE;
}

static int eval_hanging_and_siege(const Position& pos, int defender_color, const EvalParams& p) noexcept {
    int attacker = other_color(defender_color);
    int penalty = 0;
    int max_threat = 0;
    int second_threat = 0;
    int cur_b = pos.st->cap_bodies[attacker];
    int cur_g = pos.st->cap_value[attacker];
    int cur_bs0 = body_score(cur_b, p);
    int cur_bs1 = body_score(cur_b + 1, p);
    int cur_gs0 = goods_score(cur_g, p);
    int body_gain1 = cur_bs1 - cur_bs0;

    Bitboard def = pos.occ_color[defender_color];
    const Bitboard att_occ = pos.occ_color[attacker];
    while (def) {
        int sq = def.pop_lsb();
        int pid = pos.board[sq];
        const auto& ps = PIECE_SPECS[pid];
        bool is_pyr = (ps.shape == SHAPE_PYRAMID);
        int val = is_pyr ? PYR_TOTAL[ps.color][pos.piece_mask[pid]] : ps.value;
        int piece_max_threat = 0;

        auto note_hit = [&](int hval, int bodies, bool pyr_hit) noexcept {
            int bg = (bodies == 1) ? body_gain1 : (bodies == 0 ? 0 : (body_score(cur_b + bodies, p) - cur_bs0));
            int gain = bg + (goods_score(cur_g + hval, p) - cur_gs0) + (pyr_hit ? p.pyr_hit_bonus : 0);
            if (gain > 25000) gain = 25000;
            if (gain > piece_max_threat) piece_max_threat = gain;
        };

        // 1. Liberty / Siege danger
        int total_sides = ORTH1_COUNT[sq];
        int enemy_adj = (ORTH1_MASK[sq] & att_occ).popcount();
        int free_or_ally = total_sides - enemy_adj;
        int risk_scale = 1 + (val >= 150 ? 3 : (val >= 60 ? 2 : (val >= 25 ? 1 : 0)));

        if (free_or_ally == 0) {
            note_hit(val, 1, is_pyr);
            penalty += p.siege_penalty;
        } else if (free_or_ally == 1) {
            penalty += p.lib1_penalty * risk_scale;
        } else if (enemy_adj >= 1 && total_sides <= 3) {
            penalty += p.edge_adj_penalty * enemy_adj * risk_scale;
        }
        if (val >= 150 && total_sides == 2) penalty += p.big_corner_penalty;
        else if (val >= 150 && total_sides == 3) penalty += p.big_edge_penalty;

        uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
        auto check_target_match = [&](int cand) noexcept {
            if (!is_pyr) {
                if (cand == val) note_hit(val, 1, false);
                return;
            }
            int nm = pos.matching_values(pid, cand, mval, mwh, mli);
            for (int t = 0; t < nm; ++t) {
                note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), true);
            }
        };

        // 2. Fast ray check (Assault / Eruption)
        int d = 0;
        auto check_ray = [&](int asq) noexcept {
            if (asq < 0 || d < 2 || !att_occ.test(asq)) return;
            int apid = pos.board[asq];
            if (PIECE_SPECS[apid].shape != SHAPE_PYRAMID) {
                int av = PIECE_SPECS[apid].value;
                check_target_match(av * d);
                if (av % d == 0) check_target_match(av / d);
            } else {
                int av[7], na = pos.active_values(apid, av);
                for (int k = 0; k < na; ++k) {
                    check_target_match(av[k] * d);
                    if (av[k] % d == 0) check_target_match(av[k] / d);
                }
            }
        };
        check_ray(first_north(sq, pos.occ_all, d));
        check_ray(first_south(sq, pos.occ_all, d));
        check_ray(first_east(sq, pos.occ_all, d));
        check_ray(first_west(sq, pos.occ_all, d));

        // 3. Fast Meeting / Ambuscade check (fast path for non-pyramids)
        Bitboard reach = pos.attackers_reaching_normal(sq, attacker);
        if (reach) {
            int rsq[16], nr = 0;
            while (reach && nr < 16) rsq[nr++] = reach.pop_lsb();
            for (int i = 0; i < nr; ++i) {
                int pid1 = pos.board[rsq[i]];
                bool p1_pyr = (PIECE_SPECS[pid1].shape == SHAPE_PYRAMID);
                int v1[7], n1;
                if (!p1_pyr) {
                    v1[0] = PIECE_SPECS[pid1].value;
                    n1 = 1;
                    check_target_match(v1[0]);
                } else {
                    n1 = pos.active_values(pid1, v1);
                    for (int k = 0; k < n1; ++k) check_target_match(v1[k]);
                }
                for (int j = i + 1; j < nr; ++j) {
                    int pid2 = pos.board[rsq[j]];
                    if (!p1_pyr && PIECE_SPECS[pid2].shape != SHAPE_PYRAMID) {
                        int a = v1[0], b = PIECE_SPECS[pid2].value;
                        check_target_match(a + b);
                        int diff = a > b ? (a - b) : (b - a);
                        if (diff > 0) check_target_match(diff);
                    } else {
                        int v2[7], n2 = pos.active_values(pid2, v2);
                        for (int pv = 0; pv < n1; ++pv) {
                            for (int qv = 0; qv < n2; ++qv) {
                                check_target_match(v1[pv] + v2[qv]);
                                int diff = v1[pv] > v2[qv] ? (v1[pv] - v2[qv]) : (v2[qv] - v1[pv]);
                                if (diff > 0) check_target_match(diff);
                            }
                        }
                    }
                }
            }
        }

        if (piece_max_threat > max_threat) {
            second_threat = max_threat;
            max_threat = piece_max_threat;
        } else if (piece_max_threat > second_threat) {
            second_threat = piece_max_threat;
        }
    }

    if (max_threat > 0) {
        if (pos.side_to_move == attacker) {
            penalty += (max_threat * p.hang_att_max_pct) / 100 + (second_threat * p.hang_att_sec_pct) / 100;
        } else {
            penalty += (max_threat * p.hang_def_max_pct) / 100 + (second_threat * p.hang_def_sec_pct) / 100;
        }
    }
    if (penalty > WIN_BOUND - 10) penalty = WIN_BOUND - 10;
    return penalty;
}

int evaluate(const Position& pos, EvalMode mode, const EvalParams& params) noexcept {
    if (pos.st->outcome.status == STATUS_DRAW) return 0;
    if (pos.st->outcome.status == STATUS_WIN) {
        return (pos.st->outcome.winner == pos.side_to_move) ? (WIN_SCORE - 1) : -(WIN_SCORE - 1);
    }

    const EvalParams& p = (mode == EVAL_CLASSICAL_ORIG) ? ORIG_EVAL_PARAMS : params;
    int score[2] = {0, 0};

    if (mode == EVAL_MATERIAL_ONLY) {
        for (int c = 0; c < 2; ++c) {
            score[c] += pos.st->cap_bodies[c] * 180 + pos.st->cap_value[c] * 3;
            Bitboard mine = pos.occ_color[c];
            while (mine) {
                int sq = mine.pop_lsb();
                int pid = pos.board[sq];
                score[c] += piece_utility(PIECE_SPECS[pid].shape, PIECE_SPECS[pid].value, pos.piece_mask[pid], c, ORIG_EVAL_PARAMS);
                int r = sq_rank(sq);
                int adv = (c == WHITE) ? r : (15 - r);
                score[c] += adv * 2;
            }
        }
        return score[pos.side_to_move] - score[other_color(pos.side_to_move)];
    }

    for (int c = 0; c < 2; ++c) {
        score[c] += p.body_score[std::min(8, static_cast<int>(pos.st->cap_bodies[c]))];
        score[c] += goods_score(pos.st->cap_value[c], p);

        Bitboard mine = pos.occ_color[c];
        while (mine) {
            int sq = mine.pop_lsb();
            int pid = pos.board[sq];
            const auto& ps = PIECE_SPECS[pid];
            score[c] += piece_utility(ps.shape, ps.value, pos.piece_mask[pid], c, p);

            int f = sq_file(sq);
            score[c] += (f >= 2 && f <= 5) ? p.center_inner : (f == 1 || f == 6 ? p.center_mid : 0);

            uint8_t sm = pos.shape_mask_of(pid);
            int mob = 0;
            if (sm & 1) mob += (DIAG1_MASK[sq] & ~pos.occ_all).popcount();
            if (sm & 2) mob += (FLY_TRI_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
            if (sm & 4) mob += (FLY_SQ_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
            score[c] += mob * p.mob_weight;
        }

        score[c] += eval_progression_race(pos, c, p);
        score[c] -= eval_hanging_and_siege(pos, c, p);
    }

    int rel = score[pos.side_to_move] - score[other_color(pos.side_to_move)] + p.tempo;
    if (rel >= WIN_BOUND - 10) rel = WIN_BOUND - 10;
    if (rel <= -(WIN_BOUND - 10)) rel = -(WIN_BOUND - 10);
    return rel;
}

std::string dump_eval_breakdown(const Position& pos, const EvalParams& p) {
    std::ostringstream oss;
    oss << "stm=" << (pos.side_to_move == WHITE ? "w" : "b")
        << " eval_orig=" << evaluate(pos, EVAL_CLASSICAL_ORIG, ORIG_EVAL_PARAMS)
        << " eval_active=" << evaluate(pos, EVAL_CLASSICAL, p)
        << " eval_material=" << evaluate(pos, EVAL_MATERIAL_ONLY, ORIG_EVAL_PARAMS)
        << "\n";
    for (int c = 0; c < 2; ++c) {
        int b = body_score(pos.st->cap_bodies[c], p);
        int g = goods_score(pos.st->cap_value[c], p);
        int mat = 0, ctr = 0, mob_s = 0;
        Bitboard mine = pos.occ_color[c];
        while (mine) {
            int sq = mine.pop_lsb();
            int pid = pos.board[sq];
            const auto& ps = PIECE_SPECS[pid];
            mat += piece_utility(ps.shape, ps.value, pos.piece_mask[pid], c, p);
            int f = sq_file(sq);
            ctr += (f >= 2 && f <= 5) ? p.center_inner : (f == 1 || f == 6 ? p.center_mid : 0);
            uint8_t sm = pos.shape_mask_of(pid);
            int mob = 0;
            if (sm & 1) mob += (DIAG1_MASK[sq] & ~pos.occ_all).popcount();
            if (sm & 2) mob += (FLY_TRI_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
            if (sm & 4) mob += (FLY_SQ_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
            mob_s += mob * p.mob_weight;
        }
        int prog = eval_progression_race(pos, c, p);
        int hang = eval_hanging_and_siege(pos, c, p);
        oss << (c == WHITE ? "W" : "B")
            << " bodies=" << b << " goods=" << g << " util=" << mat
            << " center=" << ctr << " mob=" << mob_s
            << " prog=" << prog << " hang=" << hang
            << " eh=" << static_cast<int>(pos.enemy_half_count[c]) << "\n";
    }
    return oss.str();
}

} // namespace rith
