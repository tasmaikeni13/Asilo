#include "movepicker.h"
#include "eval.h"
#include "movegen.h"

#include <cstdlib>
#include <cstring>

namespace rith {

static inline void apply_gravity(int16_t& slot, int bonus) noexcept {
    int clamped = bonus > HIST_MAX ? HIST_MAX : (bonus < -HIST_MAX ? -HIST_MAX : bonus);
    int cur = slot;
    int next = cur + clamped - (cur * std::abs(clamped)) / HIST_MAX;
    slot = static_cast<int16_t>(next);
}

void SearchHeuristics::clear() {
    std::memset(killers, 0, sizeof(killers));
    std::memset(countermoves, 0, sizeof(countermoves));
    std::memset(history, 0, sizeof(history));
    std::memset(cap_history, 0, sizeof(cap_history));
    std::memset(cont_hist1, 0, sizeof(cont_hist1));
    std::memset(cont_hist2, 0, sizeof(cont_hist2));
}

void SearchHeuristics::update_history(int color, int pid, int to_sq, int bonus) noexcept {
    if (color < 0 || color > 1 || pid < 0 || pid >= NUM_PIECES || to_sq < 0 || to_sq >= NUM_SQUARES) return;
    apply_gravity(history[color][pid][to_sq], bonus);
}

int SearchHeuristics::get_history(int color, int pid, int to_sq) const noexcept {
    if (color < 0 || color > 1 || pid < 0 || pid >= NUM_PIECES || to_sq < 0 || to_sq >= NUM_SQUARES) return 0;
    return history[color][pid][to_sq];
}

void SearchHeuristics::update_cap_history(int color, int target_pid, int cap_kind, int bonus) noexcept {
    if (color < 0 || color > 1 || target_pid < 0 || target_pid >= NUM_PIECES || cap_kind < 0 || cap_kind >= 6) return;
    apply_gravity(cap_history[color][target_pid][cap_kind], bonus);
}

int SearchHeuristics::get_cap_history(int color, int target_pid, int cap_kind) const noexcept {
    if (color < 0 || color > 1 || target_pid < 0 || target_pid >= NUM_PIECES || cap_kind < 0 || cap_kind >= 6) return 0;
    return cap_history[color][target_pid][cap_kind];
}

void SearchHeuristics::update_cont_history(int prev1_key, int prev2_key, int curr_key, int bonus) noexcept {
    if (curr_key < 0 || curr_key >= CONT_SIZE) return;
    if (prev1_key >= 0 && prev1_key < CONT_SIZE) apply_gravity(cont_hist1[prev1_key][curr_key], bonus);
    if (prev2_key >= 0 && prev2_key < CONT_SIZE) apply_gravity(cont_hist2[prev2_key][curr_key], bonus);
}

int SearchHeuristics::get_cont_history(int prev1_key, int prev2_key, int curr_key) const noexcept {
    if (curr_key < 0 || curr_key >= CONT_SIZE) return 0;
    int s = 0;
    if (prev1_key >= 0 && prev1_key < CONT_SIZE) s += cont_hist1[prev1_key][curr_key];
    if (prev2_key >= 0 && prev2_key < CONT_SIZE) s += cont_hist2[prev2_key][curr_key];
    return s;
}

MovePicker::MovePicker(const Position& pos, Move tt_move, const SearchHeuristics& h,
                       MovePickerBuf& buf, int ply, bool qsearch_only_caps,
                       bool use_cap_hist, bool use_cont_hist,
                       bool use_danger_order) noexcept
    : pos_(pos), h_(h), buf_(buf), tt_move_(tt_move), qsearch_(qsearch_only_caps),
      use_cap_hist_(use_cap_hist), use_cont_hist_(use_cont_hist),
      use_danger_order_(use_danger_order) {
    if (ply >= 0 && ply < MAX_PLY) {
        k0_ = h.killers[ply][0];
        k1_ = h.killers[ply][1];
    } else {
        k0_ = k1_ = MOVE_NONE;
    }

    cm_ = MOVE_NONE;
    prev1_key_ = -1;
    prev2_key_ = -1;
    const StateInfo* st1 = pos.st;
    if (st1 && st1->moved_pid >= 0 && st1->moved_to >= 0) {
        cm_ = h.countermoves[st1->moved_pid][st1->moved_to];
        prev1_key_ = cont_key(st1->moved_pid, st1->moved_to);
    }
    if (st1 && st1->prev && st1->prev->moved_pid >= 0 && st1->prev->moved_to >= 0) {
        prev2_key_ = cont_key(st1->prev->moved_pid, st1->prev->moved_to);
    }

    if (tt_move_.is_none() || !is_pseudo_move_legal(pos_, tt_move_)) {
        tt_move_ = MOVE_NONE;
        stage_ = ST_GEN_CAPS;
    }
}

int MovePicker::score_capture(Move m, const CapSummary& s) const noexcept {
    int side = pos_.side_to_move;
    int val = s.value;
    int bodies = s.bodies;
    bool pyr_hit = (s.flags & 1) != 0;
    int score = 200000 + val * 16 + bodies * 2200 + (pyr_hit ? 450 : 0);

    // Massive boost for immediate Common Victory capture
    if (pos_.st->cap_bodies[side] + bodies >= 8 || pos_.st->cap_value[side] + val >= 500) {
        score += 5000000;
    }

    if (use_cap_hist_ && s.primary_tpid >= 0) {
        score += h_.get_cap_history(side, s.primary_tpid, s.cap_kind) / 8;
    }

    if (m.action() == ACT_CAPTURE) {
        // Stationary captures never expose the attacker by moving it
        score += 250;
    } else if (m.action() == ACT_MOVE) {
        int fsq = m.from_sq();
        int tsq = m.to_sq();
        int pid = pos_.board[fsq];
        if (pid >= 0) {
            score -= pos_.piece_value(pid) / 4;
            if (use_danger_order_) {
                int max_loss = 0;
                if (is_moved_piece_hanging(pos_, fsq, tsq, &max_loss)) {
                    // Counter-capture SEE/danger penalty: order poisoned captures below safe ones
                    int opp = other_color(side);
                    int opp_b = pos_.st->cap_bodies[opp];
                    int opp_g = pos_.st->cap_value[opp];
                    if (opp_b >= 7 || opp_g + max_loss >= 500) {
                        score -= 120000; // blunders immediate Common Victory!
                    } else {
                        score -= (max_loss * 10 + 1800);
                    }
                }
            }
        }
    }
    return score;
}

int MovePicker::score_quiet(Move m) const noexcept {
    if (m == k0_) return 100000;
    if (m == k1_) return 95000;
    if (m == cm_) return 90000;

    int side = pos_.side_to_move;
    int fsq = m.from_sq();
    int tsq = m.to_sq();
    int pid = pos_.board[fsq];
    int s = h_.get_history(side, pid, tsq);
    if (use_cont_hist_ && pid >= 0) {
        s += h_.get_cont_history(prev1_key_, prev2_key_, cont_key(pid, tsq)) / 2;
    }

    // Mild positional prior: advancing into/toward enemy camp
    int r_from = sq_rank(fsq);
    int r_to = sq_rank(tsq);
    int adv_delta = (side == WHITE) ? (r_to - r_from) : (r_from - r_to);
    s += adv_delta * 12;
    if (!is_enemy_half(side, fsq) && is_enemy_half(side, tsq)) s += 180;
    if (is_enemy_half(side, tsq) && pos_.enemy_half_count[side] >= 2) s += 320;

    if (use_danger_order_ && pid >= 0) {
        int opp = other_color(side);
        Bitboard adj = ORTH1_MASK[tsq];
        int opp_adj = (adj & pos_.occ_color[opp]).popcount();
        int total_sides = ORTH1_COUNT[tsq];
        if (opp_adj == total_sides) {
            s -= 16000; // walking directly into a Siege!
        } else if (opp_adj == total_sides - 1) {
            s -= 600;
        }
        // Extra guard against blundering high-value pieces (S361/S289/S153/Pyramids) into capture
        if (pos_.piece_value(pid) >= 90) {
            int max_loss = 0;
            if (is_moved_piece_hanging(pos_, fsq, tsq, &max_loss)) {
                s -= 4000 + max_loss * 12;
            }
        }
    }
    return s;
}

int MovePicker::pick_best_cap() noexcept {
    int best_i = cap_idx_;
    int best_s = buf_.cap_scores[cap_idx_];
    for (int i = cap_idx_ + 1; i < cap_count_; ++i) {
        if (buf_.cap_scores[i] > best_s) {
            best_s = buf_.cap_scores[i];
            best_i = i;
        }
    }
    if (best_i != cap_idx_) {
        std::swap(buf_.caps[cap_idx_], buf_.caps[best_i]);
        std::swap(buf_.cap_sum[cap_idx_], buf_.cap_sum[best_i]);
        std::swap(buf_.cap_scores[cap_idx_], buf_.cap_scores[best_i]);
    }
    return cap_idx_++;
}

Move MovePicker::pick_best_quiet() noexcept {
    int best_i = quiet_idx_;
    int best_s = buf_.quiet_scores[quiet_idx_];
    for (int i = quiet_idx_ + 1; i < quiet_count_; ++i) {
        if (buf_.quiet_scores[i] > best_s) {
            best_s = buf_.quiet_scores[i];
            best_i = i;
        }
    }
    Move m = buf_.quiets[best_i];
    if (best_i != quiet_idx_) {
        std::swap(buf_.quiets[quiet_idx_], buf_.quiets[best_i]);
        std::swap(buf_.quiet_scores[quiet_idx_], buf_.quiet_scores[best_i]);
    }
    ++quiet_idx_;
    return m;
}

Move MovePicker::next_move(bool& out_is_capture,
                           const MoveEffect*& out_effs, int& out_neff,
                           CapSummary& out_sum) noexcept {
    while (true) {
        switch (stage_) {
        case ST_TT: {
            stage_ = ST_GEN_CAPS;
            if (tt_move_) {
                if (tt_move_.action() == ACT_CAPTURE) {
                    out_is_capture = true;
                    out_effs = nullptr;
                    out_neff = -1;
                    out_sum = stationary_capture_summary(pos_, tt_move_);
                } else if (tt_move_.action() == ACT_FLY) {
                    out_is_capture = false;
                    out_effs = nullptr;
                    out_neff = 0;
                    out_sum = CapSummary{};
                } else {
                    int ne = pos_.compute_move_effects(tt_move_.from_sq(), tt_move_.to_sq(), buf_.tt_effs);
                    out_effs = buf_.tt_effs;
                    out_neff = ne;
                    out_is_capture = (ne > 0);
                    out_sum = CapSummary{};
                    if (ne > 0) {
                        uint32_t total = 0, bodies = 0;
                        uint8_t flags = 0;
                        int8_t ptpid = -1;
                        for (int i = 0; i < ne; ++i) {
                            total += buf_.tt_effs[i].removed_value;
                            bodies += buf_.tt_effs[i].removed_body;
                            int tpid = pos_.board[buf_.tt_effs[i].target_sq];
                            if (tpid >= 0) {
                                if (ptpid < 0) ptpid = static_cast<int8_t>(tpid);
                                if (PIECE_SPECS[tpid].shape == SHAPE_PYRAMID) flags |= 1;
                            }
                        }
                        out_sum.value = static_cast<uint16_t>(total > 65535 ? 65535 : total);
                        out_sum.bodies = static_cast<uint8_t>(bodies > 255 ? 255 : bodies);
                        out_sum.flags = flags;
                        out_sum.eff_count = static_cast<uint8_t>(ne);
                        out_sum.primary_tpid = ptpid;
                    }
                }
                if (qsearch_ && !out_is_capture) continue;
                return tt_move_;
            }
            break;
        }
        case ST_GEN_CAPS: {
            if (qsearch_) {
                cap_count_ = generate_capture_moves_summary(pos_, buf_.caps, buf_.cap_sum,
                                                            buf_.eff_buf, MAX_CACHED_EFFS);
                quiet_count_ = 0;
            } else {
                generate_split_moves(pos_, buf_.caps, buf_.cap_sum, cap_count_,
                                     buf_.quiets, quiet_count_,
                                     buf_.eff_buf, MAX_CACHED_EFFS);
            }
            cap_idx_ = 0;
            quiet_idx_ = 0;
            quiets_scored_ = false;
            for (int i = 0; i < cap_count_; ++i) {
                buf_.cap_scores[i] = score_capture(buf_.caps[i], buf_.cap_sum[i]);
            }
            stage_ = ST_CAPS;
            break;
        }
        case ST_CAPS: {
            while (cap_idx_ < cap_count_) {
                int k = pick_best_cap();
                Move m = buf_.caps[k];
                if (m == tt_move_) continue;
                out_is_capture = true;
                out_sum = buf_.cap_sum[k];
                if (out_sum.eff_slot >= 0) {
                    out_effs = buf_.eff_buf[out_sum.eff_slot];
                    out_neff = out_sum.eff_count;
                } else {
                    out_effs = nullptr;
                    out_neff = -1;
                }
                return m;
            }
            if (qsearch_) {
                stage_ = ST_DONE;
            } else {
                if (!quiets_scored_) {
                    for (int i = 0; i < quiet_count_; ++i) {
                        buf_.quiet_scores[i] = score_quiet(buf_.quiets[i]);
                    }
                    quiets_scored_ = true;
                }
                stage_ = ST_QUIETS;
            }
            break;
        }
        case ST_QUIETS: {
            while (quiet_idx_ < quiet_count_) {
                Move m = pick_best_quiet();
                if (m == tt_move_) continue;
                out_is_capture = false;
                out_effs = nullptr;
                out_neff = 0;
                out_sum = CapSummary{};
                return m;
            }
            stage_ = ST_DONE;
            break;
        }
        default:
            out_is_capture = false;
            out_effs = nullptr;
            out_neff = -1;
            out_sum = CapSummary{};
            return MOVE_NONE;
        }
    }
}

} // namespace rith
