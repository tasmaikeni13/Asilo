#include "movegen.h"

#include <cstring>

namespace rith {

static inline CapSummary summarize_stationary(const Position& pos, int tpid, int lidx1, CapKind ck) noexcept {
    CapSummary s{};
    s.flags = 2; // is_stationary
    s.eff_slot = -1;
    s.eff_count = 0;
    s.primary_tpid = static_cast<int8_t>(tpid);
    s.cap_kind = static_cast<uint8_t>(ck);
    if (tpid < 0 || tpid >= NUM_PIECES) return s;
    const auto& tps = PIECE_SPECS[tpid];
    if (tps.shape == SHAPE_PYRAMID) {
        uint8_t mask = pos.piece_mask[tpid];
        if (mask == 0) return s;
        s.flags |= 1; // pyr_hit
        if (lidx1 > 0 && lidx1 <= PYR_LAYER_COUNT[tps.color] && ((mask >> (lidx1 - 1)) & 1)) {
            s.bodies = (PYR_POPCNT[mask] == 1) ? 1 : 0;
            s.value = PYR_LAYERS[tps.color][lidx1 - 1].value;
        } else if (lidx1 == 0) {
            s.bodies = 1;
            s.value = PYR_TOTAL[tps.color][mask];
        }
    } else if (lidx1 == 0) {
        s.bodies = 1;
        s.value = tps.value;
    }
    return s;
}

CapSummary stationary_capture_summary(const Position& pos, Move m) noexcept {
    if (m.action() != ACT_CAPTURE) return CapSummary{};
    int tsq = m.to_sq();
    int tpid = pos.board[tsq];
    return summarize_stationary(pos, tpid, m.layer_idx_plus1(), m.cap_kind());
}

static inline CapSummary summarize_effects(const Position& pos, const MoveEffect* effs, int neff, int slot) noexcept {
    CapSummary s{};
    uint32_t total = 0;
    uint32_t bodies = 0;
    uint8_t flags = 0;
    int8_t ptpid = -1;
    for (int i = 0; i < neff; ++i) {
        total += effs[i].removed_value;
        bodies += effs[i].removed_body;
        int tpid = pos.board[effs[i].target_sq];
        if (tpid >= 0) {
            if (ptpid < 0) ptpid = static_cast<int8_t>(tpid);
            if (PIECE_SPECS[tpid].shape == SHAPE_PYRAMID) flags |= 1;
        }
    }
    s.value = static_cast<uint16_t>(total > 65535 ? 65535 : total);
    s.bodies = static_cast<uint8_t>(bodies > 255 ? 255 : bodies);
    s.flags = flags;
    s.eff_slot = static_cast<int8_t>(slot);
    s.eff_count = static_cast<uint8_t>(neff);
    s.primary_tpid = ptpid;
    s.cap_kind = 0;
    return s;
}

static int gen_stationary_impl(const Position& pos, Move* out, CapSummary* sum, int max_out) noexcept {
    if (max_out <= 0) return 0;
    int color = pos.side_to_move;
    int enemy = other_color(color);
    int n = 0;

    auto emit = [&](Move mv, int tpid, int lidx1, CapKind ck) noexcept {
        out[n] = mv;
        if (sum) sum[n] = summarize_stationary(pos, tpid, lidx1, ck);
        ++n;
    };

    Bitboard enemies = pos.occ_color[enemy];
    while (enemies && n < max_out) {
        int tsq = enemies.pop_lsb();
        int tpid = pos.board[tsq];
        uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];

        // 1. Siege
        if (pos.is_besieged(tsq, color)) {
            emit(Move::make_capture(-1, tsq, CAP_SIEGE, 0, 0), tpid, 0, CAP_SIEGE);
            if (n >= max_out) return n;
        }

        // 2. Meeting + 3. Ambuscade
        Bitboard reach = pos.attackers_reaching_normal(tsq, color);
        int rsq[16];
        int nr = 0;
        Bitboard rc = reach;
        while (rc && nr < 16) rsq[nr++] = rc.pop_lsb();

        for (int i = 0; i < nr && n < max_out; ++i) {
            int asq = rsq[i];
            int apid = pos.board[asq];
            int av[7];
            int na = pos.active_values(apid, av);
            uint8_t seen_m = 0;
            for (int k = 0; k < na && n < max_out; ++k) {
                int nm = pos.matching_values(tpid, av[k], mval, mwh, mli);
                for (int t = 0; t < nm && n < max_out; ++t) {
                    uint8_t bit = static_cast<uint8_t>(1u << mli[t]);
                    if (!(seen_m & bit)) {
                        seen_m |= bit;
                        emit(Move::make_capture(asq, tsq, CAP_MEETING, 0, mli[t]), tpid, mli[t], CAP_MEETING);
                    }
                }
            }
        }
        if (n >= max_out) return n;

        for (int i = 0; i < nr && n < max_out; ++i) {
            int a1sq = rsq[i];
            int v1[7];
            int n1 = pos.active_values(pos.board[a1sq], v1);
            for (int j = i + 1; j < nr && n < max_out; ++j) {
                int a2sq = rsq[j];
                int v2[7];
                int n2 = pos.active_values(pos.board[a2sq], v2);
                uint8_t seen_b = 0;
                for (int p = 0; p < n1 && n < max_out; ++p) {
                    for (int q = 0; q < n2 && n < max_out; ++q) {
                        int nm = pos.matching_values(tpid, v1[p] + v2[q], mval, mwh, mli);
                        for (int t = 0; t < nm && n < max_out; ++t) {
                            uint8_t bit = static_cast<uint8_t>(1u << mli[t]);
                            if (!(seen_b & bit)) {
                                seen_b |= bit;
                                emit(Move::make_capture(a1sq, tsq, CAP_AMBUSCADE, a2sq, mli[t]), tpid, mli[t], CAP_AMBUSCADE);
                            }
                        }
                        if (v1[p] != v2[q] && n < max_out) {
                            int diff = v1[p] > v2[q] ? (v1[p] - v2[q]) : (v2[q] - v1[p]);
                            nm = pos.matching_values(tpid, diff, mval, mwh, mli);
                            for (int t = 0; t < nm && n < max_out; ++t) {
                                uint8_t bit = static_cast<uint8_t>(1u << mli[t]);
                                if (!(seen_b & bit)) {
                                    seen_b |= bit;
                                    emit(Move::make_capture(a1sq, tsq, CAP_AMBUSCADE, a2sq, mli[t]), tpid, mli[t], CAP_AMBUSCADE);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (n >= max_out) return n;

        // 4. Assault & Eruption along 4 orthogonal rays
        auto ray_check = [&](int asq, int d) noexcept {
            if (asq < 0 || d < 2 || n >= max_out || !pos.occ_color[color].test(asq)) return;
            int av[7];
            int na = pos.active_values(pos.board[asq], av);
            uint8_t seen_a = 0, seen_e = 0;
            for (int k = 0; k < na && n < max_out; ++k) {
                int nm = pos.matching_values(tpid, av[k] * d, mval, mwh, mli);
                for (int t = 0; t < nm && n < max_out; ++t) {
                    uint8_t bit = static_cast<uint8_t>(1u << mli[t]);
                    if (!(seen_a & bit)) {
                        seen_a |= bit;
                        emit(Move::make_capture(asq, tsq, CAP_ASSAULT, 0, mli[t]), tpid, mli[t], CAP_ASSAULT);
                    }
                }
                if (av[k] % d == 0 && n < max_out) {
                    nm = pos.matching_values(tpid, av[k] / d, mval, mwh, mli);
                    for (int t = 0; t < nm && n < max_out; ++t) {
                        uint8_t bit = static_cast<uint8_t>(1u << mli[t]);
                        if (!(seen_e & bit)) {
                            seen_e |= bit;
                            emit(Move::make_capture(asq, tsq, CAP_ERUPTION, 0, mli[t]), tpid, mli[t], CAP_ERUPTION);
                        }
                    }
                }
            }
        };

        int d = 0;
        int asq = first_north(tsq, pos.occ_all, d); ray_check(asq, d);
        if (n >= max_out) return n;
        asq = first_south(tsq, pos.occ_all, d); ray_check(asq, d);
        if (n >= max_out) return n;
        asq = first_east(tsq, pos.occ_all, d); ray_check(asq, d);
        if (n >= max_out) return n;
        asq = first_west(tsq, pos.occ_all, d); ray_check(asq, d);
    }
    return n;
}

int generate_stationary_captures(const Position& pos, Move* out, int max_out) noexcept {
    return gen_stationary_impl(pos, out, nullptr, max_out);
}

int generate_stationary_captures(const Position& pos, Move out[MAX_MOVES]) noexcept {
    return gen_stationary_impl(pos, out, nullptr, MAX_MOVES);
}

int generate_stationary_captures_summary(const Position& pos, Move* out, CapSummary* sum, int max_out) noexcept {
    return gen_stationary_impl(pos, out, sum, max_out);
}

static inline void emit_piece_normal_moves(const Position& pos, int sq, uint8_t sm, Move* out, int& n, int max_out) noexcept {
    if (sm & 1) {
        Bitboard dst = DIAG1_MASK[sq] & ~pos.occ_all;
        while (dst && n < max_out) out[n++] = Move::make_move(sq, dst.pop_lsb());
    }
    if (sm & 2) {
        int cnt = ORTH2_COUNT[sq];
        for (int i = 0; i < cnt && n < max_out; ++i) {
            int d = ORTH2_DEST[sq][i];
            if (!pos.occ_all.test(d) && !pos.occ_all.test(ORTH2_MID[sq][i])) {
                out[n++] = Move::make_move(sq, d);
            }
        }
    }
    if (sm & 4) {
        int cnt = ORTH3_COUNT[sq];
        for (int i = 0; i < cnt && n < max_out; ++i) {
            int d = ORTH3_DEST[sq][i];
            if (!pos.occ_all.test(d) && !pos.occ_all.test(ORTH3_MID1[sq][i]) && !pos.occ_all.test(ORTH3_MID2[sq][i])) {
                out[n++] = Move::make_move(sq, d);
            }
        }
    }
}

static inline void emit_piece_flying_moves(const Position& pos, int sq, uint8_t sm, Move* out, int& n, int max_out) noexcept {
    Bitboard fly = BB_EMPTY;
    if (sm & 2) fly |= FLY_TRI_MASK[sq];
    if (sm & 4) fly |= FLY_SQ_MASK[sq];
    fly &= ~pos.occ_all;
    while (fly && n < max_out) out[n++] = Move::make_fly(sq, fly.pop_lsb());
}

int generate_all_moves(const Position& pos, Move out[MAX_MOVES]) noexcept {
    if (pos.st->outcome.status != STATUS_ONGOING) return 0;
    int color = pos.side_to_move;
    int n = 0;
    Bitboard mine = pos.occ_color[color];
    while (mine && n < MAX_MOVES) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        emit_piece_normal_moves(pos, sq, sm, out, n, MAX_MOVES);
        emit_piece_flying_moves(pos, sq, sm, out, n, MAX_MOVES);
    }
    if (n < MAX_MOVES) {
        n += generate_stationary_captures(pos, out + n, MAX_MOVES - n);
    }
    return n;
}

int generate_capture_moves_summary(const Position& pos, Move out[MAX_MOVES], CapSummary sum[MAX_MOVES],
                                   MoveEffect (*eff_buf)[MAX_CAPTURES_PER_MOVE], int eff_buf_cap) noexcept {
    if (pos.st->outcome.status != STATUS_ONGOING) return 0;
    int n = gen_stationary_impl(pos, out, sum, MAX_MOVES);
    if (n >= MAX_MOVES) return n;
    int eff_used = 0;
    int color = pos.side_to_move;
    Bitboard mine = pos.occ_color[color];
    Move tmp[16];
    MoveEffect eff_tmp[MAX_CAPTURES_PER_MOVE];
    while (mine && n < MAX_MOVES) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        int nt = 0;
        emit_piece_normal_moves(pos, sq, sm, tmp, nt, 16);
        for (int i = 0; i < nt && n < MAX_MOVES; ++i) {
            MoveEffect* dst_eff = (eff_buf && eff_used < eff_buf_cap) ? eff_buf[eff_used] : eff_tmp;
            int ne = pos.compute_move_effects(sq, tmp[i].to_sq(), dst_eff);
            if (ne > 0) {
                int slot = -1;
                if (eff_buf && eff_used < eff_buf_cap) slot = eff_used++;
                out[n] = tmp[i];
                sum[n] = summarize_effects(pos, dst_eff, ne, slot);
                ++n;
            }
        }
    }
    return n;
}

int generate_capture_moves_only(const Position& pos, Move out[MAX_MOVES]) noexcept {
    if (pos.st->outcome.status != STATUS_ONGOING) return 0;
    int n = generate_stationary_captures(pos, out, MAX_MOVES);
    if (n >= MAX_MOVES) return n;
    int color = pos.side_to_move;
    Bitboard mine = pos.occ_color[color];
    Move tmp[16];
    while (mine && n < MAX_MOVES) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        int nt = 0;
        emit_piece_normal_moves(pos, sq, sm, tmp, nt, 16);
        for (int i = 0; i < nt && n < MAX_MOVES; ++i) {
            if (pos.has_move_capture(sq, tmp[i].to_sq())) {
                out[n++] = tmp[i];
            }
        }
    }
    return n;
}

int generate_quiet_moves_only(const Position& pos, Move out[MAX_MOVES]) noexcept {
    if (pos.st->outcome.status != STATUS_ONGOING) return 0;
    int color = pos.side_to_move;
    int n = 0;
    Bitboard mine = pos.occ_color[color];
    Move tmp[16];
    while (mine && n < MAX_MOVES) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        int nt = 0;
        emit_piece_normal_moves(pos, sq, sm, tmp, nt, 16);
        for (int i = 0; i < nt && n < MAX_MOVES; ++i) {
            if (!pos.has_move_capture(sq, tmp[i].to_sq())) {
                out[n++] = tmp[i];
            }
        }
        emit_piece_flying_moves(pos, sq, sm, out, n, MAX_MOVES);
    }
    return n;
}

void generate_split_moves(const Position& pos,
                          Move caps[MAX_MOVES], CapSummary cap_sum[MAX_MOVES], int& n_caps,
                          Move quiets[MAX_MOVES], int& n_quiets,
                          MoveEffect (*eff_buf)[MAX_CAPTURES_PER_MOVE], int eff_buf_cap) noexcept {
    n_caps = 0;
    n_quiets = 0;
    if (pos.st->outcome.status != STATUS_ONGOING) return;

    n_caps = gen_stationary_impl(pos, caps, cap_sum, MAX_MOVES);
    int eff_used = 0;
    int color = pos.side_to_move;
    Bitboard mine = pos.occ_color[color];
    Move tmp[16];
    MoveEffect eff_tmp[MAX_CAPTURES_PER_MOVE];

    while (mine) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        int nt = 0;
        emit_piece_normal_moves(pos, sq, sm, tmp, nt, 16);
        for (int i = 0; i < nt; ++i) {
            MoveEffect* dst_eff = (eff_buf && eff_used < eff_buf_cap) ? eff_buf[eff_used] : eff_tmp;
            int ne = pos.compute_move_effects(sq, tmp[i].to_sq(), dst_eff);
            if (ne > 0) {
                if (n_caps < MAX_MOVES) {
                    int slot = -1;
                    if (eff_buf && eff_used < eff_buf_cap) slot = eff_used++;
                    caps[n_caps] = tmp[i];
                    cap_sum[n_caps] = summarize_effects(pos, dst_eff, ne, slot);
                    ++n_caps;
                }
            } else {
                if (n_quiets < MAX_MOVES) quiets[n_quiets++] = tmp[i];
            }
        }
        if (n_quiets < MAX_MOVES) {
            emit_piece_flying_moves(pos, sq, sm, quiets, n_quiets, MAX_MOVES);
        }
    }
}

bool has_any_legal_move(const Position& pos) noexcept {
    int color = pos.side_to_move;
    Bitboard mine = pos.occ_color[color];
    while (mine) {
        int sq = mine.pop_lsb();
        uint8_t sm = pos.shape_mask_of(pos.board[sq]);
        if ((sm & 1) && (DIAG1_MASK[sq] & ~pos.occ_all).any()) return true;
        if (sm & 2) {
            int cnt = ORTH2_COUNT[sq];
            for (int i = 0; i < cnt; ++i)
                if (!pos.occ_all.test(ORTH2_DEST[sq][i]) && !pos.occ_all.test(ORTH2_MID[sq][i])) return true;
            if ((FLY_TRI_MASK[sq] & ~pos.occ_all).any()) return true;
        }
        if (sm & 4) {
            int cnt = ORTH3_COUNT[sq];
            for (int i = 0; i < cnt; ++i)
                if (!pos.occ_all.test(ORTH3_DEST[sq][i]) && !pos.occ_all.test(ORTH3_MID1[sq][i]) && !pos.occ_all.test(ORTH3_MID2[sq][i]))
                    return true;
            if ((FLY_SQ_MASK[sq] & ~pos.occ_all).any()) return true;
        }
    }
    Move cap1[1];
    return generate_stationary_captures(pos, cap1, 1) > 0;
}

static inline bool target_matches_lidx(const Position& pos, int tpid, int cand_val, int lidx1) noexcept {
    uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
    int nm = pos.matching_values(tpid, cand_val, mval, mwh, mli);
    for (int t = 0; t < nm; ++t) {
        if (mli[t] == lidx1) return true;
    }
    return false;
}

bool is_pseudo_move_legal(const Position& pos, Move m) noexcept {
    if (m.is_none() || pos.st->outcome.status != STATUS_ONGOING) return false;
    int color = pos.side_to_move;
    Action act = m.action();
    if (act == ACT_MOVE || act == ACT_FLY) {
        if ((m.raw >> 16) != 0) return false;
        int fsq = m.from_sq();
        int tsq = m.to_sq();
        if (fsq == tsq || pos.occ_all.test(tsq)) return false;
        int pid = pos.board[fsq];
        if (pid < 0 || PIECE_SPECS[pid].color != color) return false;
        uint8_t sm = pos.shape_mask_of(pid);
        if (act == ACT_FLY) {
            if ((sm & 2) && FLY_TRI_MASK[fsq].test(tsq)) return true;
            if ((sm & 4) && FLY_SQ_MASK[fsq].test(tsq)) return true;
            return false;
        }
        if ((sm & 1) && DIAG1_MASK[fsq].test(tsq)) return true;
        if ((sm & 2) && ORTH2_MASK[fsq].test(tsq)) {
            int cnt = ORTH2_COUNT[fsq];
            for (int i = 0; i < cnt; ++i)
                if (ORTH2_DEST[fsq][i] == tsq) return !pos.occ_all.test(ORTH2_MID[fsq][i]);
        }
        if ((sm & 4) && ORTH3_MASK[fsq].test(tsq)) {
            int cnt = ORTH3_COUNT[fsq];
            for (int i = 0; i < cnt; ++i)
                if (ORTH3_DEST[fsq][i] == tsq)
                    return !pos.occ_all.test(ORTH3_MID1[fsq][i]) && !pos.occ_all.test(ORTH3_MID2[fsq][i]);
        }
        return false;
    }
    if (act != ACT_CAPTURE) return false;

    int enemy = other_color(color);
    int tsq = m.to_sq();
    int tpid = pos.board[tsq];
    if (tpid < 0 || PIECE_SPECS[tpid].color != enemy) return false;

    CapKind ck = m.cap_kind();
    int lidx1 = m.layer_idx_plus1();
    if (ck == CAP_SIEGE) {
        if (m != Move::make_capture(-1, tsq, CAP_SIEGE, 0, 0)) return false;
        return pos.is_besieged(tsq, color);
    }
    if (ck == CAP_MEETING) {
        int asq = m.from_sq();
        if (m != Move::make_capture(asq, tsq, CAP_MEETING, 0, lidx1)) return false;
        if (!pos.attackers_reaching_normal(tsq, color).test(asq)) return false;
        int av[7];
        int na = pos.active_values(pos.board[asq], av);
        for (int k = 0; k < na; ++k) {
            if (target_matches_lidx(pos, tpid, av[k], lidx1)) return true;
        }
        return false;
    }
    if (ck == CAP_AMBUSCADE) {
        int a1sq = m.from_sq();
        int a2sq = m.attacker2_sq();
        if (a1sq >= a2sq || m != Move::make_capture(a1sq, tsq, CAP_AMBUSCADE, a2sq, lidx1)) return false;
        Bitboard reach = pos.attackers_reaching_normal(tsq, color);
        if (!reach.test(a1sq) || !reach.test(a2sq)) return false;
        int v1[7], v2[7];
        int n1 = pos.active_values(pos.board[a1sq], v1);
        int n2 = pos.active_values(pos.board[a2sq], v2);
        for (int p = 0; p < n1; ++p) {
            for (int q = 0; q < n2; ++q) {
                if (target_matches_lidx(pos, tpid, v1[p] + v2[q], lidx1)) return true;
                if (v1[p] != v2[q]) {
                    int diff = v1[p] > v2[q] ? (v1[p] - v2[q]) : (v2[q] - v1[p]);
                    if (target_matches_lidx(pos, tpid, diff, lidx1)) return true;
                }
            }
        }
        return false;
    }
    if (ck == CAP_ASSAULT || ck == CAP_ERUPTION) {
        int asq = m.from_sq();
        if (m != Move::make_capture(asq, tsq, ck, 0, lidx1)) return false;
        if (!pos.occ_color[color].test(asq)) return false;
        int d = 0;
        int dist = -1;
        if (first_north(tsq, pos.occ_all, d) == asq) dist = d;
        else if (first_south(tsq, pos.occ_all, d) == asq) dist = d;
        else if (first_east(tsq, pos.occ_all, d) == asq) dist = d;
        else if (first_west(tsq, pos.occ_all, d) == asq) dist = d;
        if (dist < 2) return false;
        int av[7];
        int na = pos.active_values(pos.board[asq], av);
        for (int k = 0; k < na; ++k) {
            if (ck == CAP_ASSAULT) {
                if (target_matches_lidx(pos, tpid, av[k] * dist, lidx1)) return true;
            } else {
                if (av[k] % dist == 0 && target_matches_lidx(pos, tpid, av[k] / dist, lidx1)) return true;
            }
        }
        return false;
    }
    return false;
}

int move_capture_value(const Position& pos, Move m, int& out_bodies, bool& out_pyr_hit) noexcept {
    out_bodies = 0;
    out_pyr_hit = false;
    Action act = m.action();
    if (act == ACT_FLY) return 0;
    if (act == ACT_CAPTURE) {
        CapSummary s = stationary_capture_summary(pos, m);
        out_bodies = s.bodies;
        out_pyr_hit = (s.flags & 1) != 0;
        return s.value;
    }
    if (act != ACT_MOVE) return 0;
    int fsq = m.from_sq();
    int tsq = m.to_sq();
    if (fsq == tsq || pos.board[fsq] < 0 || pos.board[tsq] >= 0) return 0;
    MoveEffect effs[MAX_CAPTURES_PER_MOVE];
    int ne = pos.compute_move_effects(fsq, tsq, effs);
    int total = 0;
    for (int i = 0; i < ne; ++i) {
        total += effs[i].removed_value;
        out_bodies += effs[i].removed_body;
        int tpid = pos.board[effs[i].target_sq];
        if (tpid >= 0 && PIECE_SPECS[tpid].shape == SHAPE_PYRAMID) out_pyr_hit = true;
    }
    return total;
}

} // namespace rith
