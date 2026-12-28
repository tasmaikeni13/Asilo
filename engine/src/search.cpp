#include "search.h"
#include "movegen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

namespace rith {

void RootSnapshot::capture(const Position& src) {
    chain.clear();
    if (src.st == nullptr) {
        pos = src;
        return;
    }
    int max_back = std::min<int>(std::max<int>(src.st->no_capture_plies, 0) + 4, 160);
    std::vector<StateInfo> rev;
    rev.reserve(static_cast<size_t>(max_back) + 1);
    const StateInfo* cur = src.st;
    for (int i = 0; i <= max_back && cur != nullptr; ++i) {
        rev.push_back(*cur);
        cur = cur->prev;
    }
    chain.resize(rev.size());
    for (size_t i = 0; i < rev.size(); ++i) {
        chain[i] = rev[rev.size() - 1 - i];
        chain[i].prev = (i > 0) ? &chain[i - 1] : nullptr;
    }
    pos = src;
    pos.st = &chain.back();
}

SearchConfig SearchConfig::preset_baseline() {
    SearchConfig c;
    c.use_tt = false;
    c.use_pvs = false;
    c.use_aspiration = false;
    c.use_nmp = false;
    c.use_rfp = false;
    c.use_razoring = false;
    c.use_lmr = false;
    c.use_lmp = false;
    c.use_iir = false;
    c.use_history = false;
    c.use_qsearch = false;
    c.use_se = false;
    c.use_probcut = false;
    c.use_threat_ext = false;
    c.use_cap_hist = false;
    c.use_cont_hist = false;
    c.use_cut_lmr = false;
    c.use_danger_order = false;
    c.eval_mode = EVAL_MATERIAL_ONLY;
    c.eval_params = ORIG_EVAL_PARAMS;
    return c;
}

SearchConfig SearchConfig::preset_tt_pvs() {
    SearchConfig c = preset_baseline();
    c.use_tt = true;
    c.use_pvs = true;
    c.use_aspiration = true;
    c.use_history = true;
    c.use_qsearch = true;
    c.eval_mode = EVAL_MATERIAL_ONLY;
    return c;
}

SearchConfig SearchConfig::preset_pruning() {
    SearchConfig c = preset_tt_pvs();
    c.use_nmp = true;
    c.use_rfp = true;
    c.use_razoring = true;
    c.use_lmr = true;
    c.use_lmp = true;
    c.use_iir = true;
    c.eval_mode = EVAL_MATERIAL_ONLY;
    return c;
}

SearchConfig SearchConfig::preset_full() {
    SearchConfig c = preset_pruning();
    c.use_se = false;
    c.use_probcut = true;
    c.use_threat_ext = false;
    c.use_cap_hist = true;
    c.use_cont_hist = false;
    c.use_cut_lmr = false;
    c.use_danger_order = false;
    c.eval_mode = EVAL_CLASSICAL;
    c.eval_params = DEFAULT_EVAL_PARAMS;
    return c;
}

SearchConfig SearchConfig::preset_classical_orig() {
    SearchConfig c = preset_full();
    c.eval_mode = EVAL_CLASSICAL_ORIG;
    c.eval_params = ORIG_EVAL_PARAMS;
    return c;
}

SearchConfig SearchConfig::preset_nnue() {
    SearchConfig c = preset_full();
    c.eval_mode = EVAL_NNUE;
    return c;
}

Engine::Worker::Worker(int id, Engine* eng)
    : tid(id),
      owner(eng),
      heuristics(std::make_unique<SearchHeuristics>()),
      mp_buf(std::make_unique<MovePickerBuf[]>(MAX_PLY + 4)) {
    heuristics->clear();
}

void Engine::Worker::clear() {
    heuristics->clear();
#ifdef RITH_HAS_NNUE
    nnue_acc.reset();
#endif
}

void Engine::Worker::reset_counters() noexcept {
    local_nodes = 0;
    local_qnodes = 0;
    local_tt_hits = 0;
    flushed_nodes = 0;
    root_depth = 0;
    root_excluded.clear();
#ifdef RITH_HAS_NNUE
    nnue_acc.bind(owner->nnue_net_.get());
    nnue_acc.reset();
#endif
}

void Engine::Worker::flush_nodes() noexcept {
    if (local_nodes > flushed_nodes) {
        owner->shared_nodes_.fetch_add(local_nodes - flushed_nodes, std::memory_order_relaxed);
        flushed_nodes = local_nodes;
    }
}

bool Engine::Worker::check_limits() noexcept {
    if ((local_nodes & 2047ULL) != 0) {
        return owner->stop_.load(std::memory_order_relaxed)
            || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed));
    }
    uint64_t total = owner->shared_nodes_.fetch_add(local_nodes - flushed_nodes, std::memory_order_relaxed)
                   + (local_nodes - flushed_nodes);
    flushed_nodes = local_nodes;

    if (owner->stop_.load(std::memory_order_relaxed)) return true;
    if (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed)) return true;

    if (tid == 0) {
        if (!owner->ponder_.load(std::memory_order_relaxed)) {
            if (owner->max_nodes_ > 0 && static_cast<int64_t>(total) >= owner->max_nodes_) {
                owner->stop_.store(true, std::memory_order_relaxed);
                owner->helpers_stop_.store(true, std::memory_order_relaxed);
                return true;
            }
            if (owner->hard_time_ms_ > 0) {
                auto now = std::chrono::steady_clock::now();
                int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - owner->start_time_).count();
                if (ms >= owner->hard_time_ms_) {
                    owner->stop_.store(true, std::memory_order_relaxed);
                    owner->helpers_stop_.store(true, std::memory_order_relaxed);
                    return true;
                }
            }
        }
    }
    return false;
}

int Engine::Worker::eval_pos(const Position& pos, int ply) noexcept {
    const SearchConfig& cfg = owner->cfg_;
#ifdef RITH_HAS_NNUE
    if (cfg.eval_mode == EVAL_NNUE && owner->nnue_net_ && owner->nnue_net_->is_loaded()) {
        return nnue_acc.evaluate(pos, ply);
    }
#endif
    EvalMode m = (cfg.eval_mode == EVAL_NNUE) ? EVAL_CLASSICAL : cfg.eval_mode;
    return evaluate(pos, m, cfg.eval_params);
}

Engine::Engine() {
    init_lmr();
    tt_.resize_mb(cfg_.hash_mb);
    ensure_workers(1);
}

Engine::~Engine() {
    stop();
}

void Engine::init_lmr() {
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d >= 1 && m >= 1) {
                lmr_table_[d][m] = static_cast<int>(0.45 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 2.65);
            } else {
                lmr_table_[d][m] = 0;
            }
        }
    }
}

void Engine::ensure_workers(int n) {
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    while (static_cast<int>(workers_.size()) < n) {
        int id = static_cast<int>(workers_.size());
        workers_.push_back(std::make_unique<Worker>(id, this));
    }
    if (static_cast<int>(workers_.size()) > n) {
        workers_.resize(static_cast<size_t>(n));
    }
}

void Engine::apply_config(const SearchConfig& cfg) {
    bool resize = (cfg.hash_mb != cfg_.hash_mb);
    int new_threads = std::clamp(cfg.threads, 1, 64);
    int new_multipv = std::clamp(cfg.multipv, 1, 32);

    bool changed = resize
        || new_threads != cfg_.threads
        || new_multipv != cfg_.multipv
        || cfg.use_tt != cfg_.use_tt
        || cfg.use_pvs != cfg_.use_pvs
        || cfg.use_aspiration != cfg_.use_aspiration
        || cfg.use_nmp != cfg_.use_nmp
        || cfg.use_rfp != cfg_.use_rfp
        || cfg.use_razoring != cfg_.use_razoring
        || cfg.use_lmr != cfg_.use_lmr
        || cfg.use_lmp != cfg_.use_lmp
        || cfg.use_iir != cfg_.use_iir
        || cfg.use_history != cfg_.use_history
        || cfg.use_qsearch != cfg_.use_qsearch
        || cfg.use_se != cfg_.use_se
        || cfg.use_probcut != cfg_.use_probcut
        || cfg.use_threat_ext != cfg_.use_threat_ext
        || cfg.use_cap_hist != cfg_.use_cap_hist
        || cfg.use_cont_hist != cfg_.use_cont_hist
        || cfg.use_cut_lmr != cfg_.use_cut_lmr
        || cfg.use_danger_order != cfg_.use_danger_order
        || cfg.eval_mode != cfg_.eval_mode
        || std::memcmp(&cfg.eval_params, &cfg_.eval_params, sizeof(EvalParams)) != 0;

    cfg_ = cfg;
    cfg_.threads = new_threads;
    cfg_.multipv = new_multipv;
    ensure_workers(cfg_.threads);

    if (resize) {
        tt_.resize_mb(cfg_.hash_mb);
    } else if (changed) {
        tt_.clear();
    }
    if (changed) {
        for (auto& w : workers_) w->clear();
    }
}

void Engine::set_eval_params(const EvalParams& p) {
    cfg_.eval_params = p;
    tt_.clear();
    for (auto& w : workers_) w->clear();
}

void Engine::new_game() {
    tt_.clear();
    for (auto& w : workers_) w->clear();
}

bool Engine::load_nnue(const std::string& path, std::string& err) {
#ifdef RITH_HAS_NNUE
    auto net = std::make_unique<nnue::Network>();
    if (!net->load(path, err)) {
        return false;
    }
    nnue_net_ = std::move(net);
    tt_.clear();
    for (auto& w : workers_) {
        w->nnue_acc.bind(nnue_net_.get());
        w->clear();
    }
    return true;
#else
    err = "nnue_not_compiled";
    (void)path;
    return false;
#endif
}

void Engine::clear_nnue() {
#ifdef RITH_HAS_NNUE
    nnue_net_.reset();
    for (auto& w : workers_) {
        w->nnue_acc.bind(nullptr);
        w->nnue_acc.reset();
    }
#endif
    tt_.clear();
    for (auto& w : workers_) w->clear();
}

bool Engine::has_nnue() const noexcept {
#ifdef RITH_HAS_NNUE
    return nnue_net_ && nnue_net_->is_loaded();
#else
    return false;
#endif
}

std::string Engine::nnue_info() const {
#ifdef RITH_HAS_NNUE
    if (nnue_net_ && nnue_net_->is_loaded()) {
        std::ostringstream oss;
        nnue_net_->dump_info(oss);
        return oss.str();
    }
#endif
    return "none";
}

int Engine::eval_position(const Position& pos) const noexcept {
#ifdef RITH_HAS_NNUE
    if (cfg_.eval_mode == EVAL_NNUE && nnue_net_ && nnue_net_->is_loaded()) {
        return nnue_net_->evaluate_full(pos);
    }
#endif
    EvalMode m = (cfg_.eval_mode == EVAL_NNUE) ? EVAL_CLASSICAL : cfg_.eval_mode;
    return evaluate(pos, m, cfg_.eval_params);
}

void Engine::stop() noexcept {
    {
        std::lock_guard<std::mutex> lk(wait_mu_);
        stop_.store(true, std::memory_order_relaxed);
        helpers_stop_.store(true, std::memory_order_relaxed);
    }
    wait_cv_.notify_all();
}

void Engine::ponderhit() noexcept {
    ponder_.store(false, std::memory_order_relaxed);
    wait_cv_.notify_all();
}

bool Engine::is_excluded_root(const Worker& w, Move m) const noexcept {
    for (Move ex : w.root_excluded) {
        if (ex == m) return true;
    }
    return false;
}

int Engine::Worker::qsearch(Position& pos, int alpha, int beta, int ply) {
    ++local_nodes;
    ++local_qnodes;
    pv_len[ply] = ply;
    if (check_limits()) return 0;

    if (pos.st->outcome.status == STATUS_DRAW) return 0;
    if (pos.st->outcome.status == STATUS_WIN) {
        return (pos.st->outcome.winner == pos.side_to_move) ? (WIN_SCORE - ply) : -(WIN_SCORE - ply);
    }
    if (ply >= MAX_PLY - 2) return eval_pos(pos, ply);

    // Crucial Rithmomachia qsearch rule: detect quiet 1-ply Proper Victory wins!
    if (pos.enemy_half_count[pos.side_to_move] >= 2) {
        if (find_immediate_proper_win(pos, pos.side_to_move)) {
            return WIN_SCORE - ply - 1;
        }
    }

    int stand_pat = eval_pos(pos, ply);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    const SearchConfig& cfg = owner->cfg_;
    const EvalParams& ep = (cfg.eval_mode == EVAL_CLASSICAL_ORIG) ? ORIG_EVAL_PARAMS : cfg.eval_params;
    int side = pos.side_to_move;
    int opp = other_color(side);
    int cur_b = pos.st->cap_bodies[side];
    int cur_g = pos.st->cap_value[side];
    int opp_b = pos.st->cap_bodies[opp];
    int opp_g = pos.st->cap_value[opp];
    // Exact upper bounds: max Black piece = S361 (500-361=139), max White piece = S289 (500-289=211)
    int w_thresh = (side == WHITE) ? 139 : 211;
    int o_thresh = (opp == WHITE) ? 139 : 211;
    bool near_common = (cur_b >= 5 || opp_b >= 5 || std::abs(alpha) >= WIN_BOUND
                     || (cur_g >= w_thresh && cur_g + max_enemy_piece_value(pos, opp) >= 500)
                     || (opp_g >= o_thresh && opp_g + max_enemy_piece_value(pos, side) >= 500));

    int opp_threat_checked = -1;
    MovePicker mp(pos, MOVE_NONE, *heuristics, mp_buf[ply], ply, true,
                  cfg.use_cap_hist, cfg.use_cont_hist, cfg.use_danger_order);
    bool is_cap = false;
    const MoveEffect* effs = nullptr;
    int neff = -1;
    CapSummary csum{};
    Move m;
    while ((m = mp.next_move(is_cap, effs, neff, csum))) {
        if (!near_common) {
            bool ph = (csum.flags & 1) != 0;
            int b = csum.bodies;
            int cv = csum.value;
            if (!ph && cur_b + b < 8 && cur_g + cv < 500) {
                int body_gain = body_score(cur_b + b, ep) - body_score(cur_b, ep);
                int goods_gain = goods_score(cur_g + cv, ep) - goods_score(cur_g, ep);
                int delta = body_gain + goods_gain + b * 200 + 500;
                if (stand_pat + delta < alpha) {
                    if (opp_threat_checked < 0) {
                        opp_threat_checked = has_any_stationary_threat(pos, opp) ? 1 : 0;
                    }
                    if (!opp_threat_checked) continue;
                }
            }
        }
        pos.make_move_cached(m, state_pool[ply], effs, neff);
#ifdef RITH_HAS_NNUE
        if (cfg.eval_mode == EVAL_NNUE) nnue_acc.mark_dirty(ply + 1);
#endif
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
        pos.unmake_move();
        if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
            return 0;
        }
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

int Engine::Worker::negamax(Position& pos, int depth, int alpha, int beta, int ply,
                            bool is_pv, bool allow_null, bool cut_node, Move excluded_move) {
    pv_len[ply] = ply;
    ++local_nodes;
    if (check_limits()) return 0;

    if (pos.st->outcome.status == STATUS_DRAW) return 0;
    if (pos.st->outcome.status == STATUS_WIN) {
        return (pos.st->outcome.winner == pos.side_to_move) ? (WIN_SCORE - ply) : -(WIN_SCORE - ply);
    }

    const SearchConfig& cfg = owner->cfg_;
    const bool is_root = (ply == 0);
    const bool has_root_excl = is_root && !root_excluded.empty();

    if (depth <= 0) {
        return cfg.use_qsearch ? qsearch(pos, alpha, beta, ply) : eval_pos(pos, ply);
    }
    if (ply >= MAX_PLY - 2) return eval_pos(pos, ply);

    // Win-distance pruning
    int r_alpha = std::max(alpha, -WIN_SCORE + ply);
    int r_beta = std::min(beta, WIN_SCORE - ply - 1);
    if (r_alpha >= r_beta) return r_alpha;
    alpha = r_alpha;
    beta = r_beta;

    int orig_alpha = alpha;
    Move tt_move = MOVE_NONE;
    TTEntry tte{};
    bool tt_hit = false;

    if (cfg.use_tt && excluded_move.is_none() && !has_root_excl) {
        tt_hit = owner->tt_.probe(pos.st->hash, tte);
        if (tt_hit) {
            ++local_tt_hits;
            tt_move = tte.best_move;
            if (!is_pv && tte.depth >= depth) {
                int ts = score_from_tt(tte.score, ply);
                if (tte.flag == TT_EXACT) return ts;
                if (tte.flag == TT_LOWER && ts >= beta) return ts;
                if (tte.flag == TT_UPPER && ts <= alpha) return ts;
            }
        }
    }

    int static_eval = (tt_hit && tte.eval != NO_SCORE && cfg.use_tt && cfg.eval_mode != EVAL_NNUE)
        ? static_cast<int>(tte.eval)
        : eval_pos(pos, ply);
    static_eval_stack[ply] = static_eval;
    bool improving = (ply >= 2) && (static_eval > static_eval_stack[ply - 2]);

    // Crucial Rithmomachia win-in-1 detection (quiet MOVE/FLY Proper Victory!)
    if (excluded_move.is_none() && !has_root_excl && pos.enemy_half_count[pos.side_to_move] >= 2) {
        Move wm = find_immediate_proper_win(pos, pos.side_to_move);
        if (wm) {
            int win_score = WIN_SCORE - ply - 1;
            pv_table[ply][ply] = wm;
            pv_len[ply] = ply + 1;
            if (cfg.use_tt) {
                owner->tt_.store(pos.st->hash, wm, score_to_tt(win_score, ply), static_eval, std::max(depth, 1), TT_EXACT);
            }
            return win_score;
        }
    }

    // Tactical danger flags (exact Rithmomachia equivalents of check & mate threats!)
    // Note: when opp has an immediate 1-ply Proper win, has_progression_threat(pos, opp) is already true.
    int side = pos.side_to_move;
    int opp = other_color(side);
    bool in_proper_check = cfg.use_threat_ext && (pos.enemy_half_count[opp] >= 2 && find_immediate_proper_win(pos, opp));
    bool proper_danger = in_proper_check
                      || (pos.enemy_half_count[0] >= 2 && has_progression_threat(pos, 0))
                      || (pos.enemy_half_count[1] >= 2 && has_progression_threat(pos, 1));
    // Exact upper bounds: max Black piece = S361 (need >=139), max White piece = S289 (need >=211)
    bool common_danger = (pos.st->cap_bodies[0] >= 5 || pos.st->cap_bodies[1] >= 5
                       || (pos.st->cap_value[0] >= 139 && pos.st->cap_value[0] + max_enemy_piece_value(pos, BLACK) >= 500)
                       || (pos.st->cap_value[1] >= 211 && pos.st->cap_value[1] + max_enemy_piece_value(pos, WHITE) >= 500));
    bool near_win = common_danger || proper_danger;
    bool near_quiet_draw = (pos.st->no_capture_plies >= MAX_NO_CAPTURE_PLIES - 2);

    // Reverse Futility Pruning (disabled near Proper/Common Victory or quiet draw)
    if (cfg.use_rfp && !is_pv && excluded_move.is_none() && !near_win && !near_quiet_draw
        && depth <= 5 && std::abs(beta) < WIN_BOUND) {
        int margin = (improving ? 95 : 145) * depth;
        if (static_eval - margin >= beta) {
            return static_eval - margin;
        }
    }

    // Razoring at low depth (disabled near Proper/Common wins or quiet draw)
    if (cfg.use_razoring && !is_pv && excluded_move.is_none() && !near_win && !near_quiet_draw
        && depth <= 2 && std::abs(alpha) < WIN_BOUND) {
        if (static_eval + 280 * depth <= alpha) {
            int q = qsearch(pos, alpha, beta, ply);
            if (q <= alpha) return q;
        }
    }

    // Null Move Pruning (disabled near Proper/Common wins or quiet draw)
    if (cfg.use_nmp && !is_pv && excluded_move.is_none() && allow_null && !near_win && !near_quiet_draw
        && depth >= 3 && static_eval >= beta && std::abs(beta) < WIN_BOUND) {
        int R = 3 + depth / 5 + std::min(2, (static_eval - beta) / 280);
        if (cfg.use_qsearch || depth - 1 - R >= 1) {
            bool in_danger = has_any_stationary_threat(pos, opp);
            if (!in_danger) {
                pos.make_null_move(state_pool[ply]);
#ifdef RITH_HAS_NNUE
                if (cfg.eval_mode == EVAL_NNUE) nnue_acc.mark_dirty(ply + 1);
#endif
                owner->tt_.prefetch(pos.st->hash);
                int nscore = -negamax(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, false, !cut_node, MOVE_NONE);
                pos.unmake_null_move();
                if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
                    return 0;
                }
                if (nscore >= beta) {
                    if (nscore >= WIN_BOUND) nscore = beta;
                    if (depth < 9) return nscore;
                    int vscore = negamax(pos, depth - 1 - R, beta - 1, beta, ply, false, false, false, MOVE_NONE);
                    pv_len[ply] = ply;
                    if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
                        return 0;
                    }
                    if (vscore >= beta) return nscore;
                }
            }
        }
    }

    // ProbCut (non-PV, safe tactical gates, depth >= 5)
    if (cfg.use_probcut && !is_pv && excluded_move.is_none() && !near_win && !near_quiet_draw
        && depth >= 5 && std::abs(beta) < WIN_BOUND - 100) {
        int pc_beta = beta + 220 - (improving ? 30 : 0);
        if (pc_beta < WIN_BOUND - 100
            && !(tt_hit && tte.depth >= depth - 3 && score_from_tt(tte.score, ply) < pc_beta)) {
            const EvalParams& ep = (cfg.eval_mode == EVAL_CLASSICAL_ORIG) ? ORIG_EVAL_PARAMS : cfg.eval_params;
            MovePicker pc_mp(pos, tt_move, *heuristics, mp_buf[ply], ply, true,
                             cfg.use_cap_hist, cfg.use_cont_hist, cfg.use_danger_order);
            bool pc_cap = false;
            const MoveEffect* pc_effs = nullptr;
            int pc_neff = -1;
            CapSummary pc_sum{};
            Move pcm;
            int pc_tried = 0;
            while (pc_tried < 4 && (pcm = pc_mp.next_move(pc_cap, pc_effs, pc_neff, pc_sum))) {
                if (!pc_cap) continue;
                int cur_b = pos.st->cap_bodies[side];
                int cur_g = pos.st->cap_value[side];
                int gain = (body_score(cur_b + pc_sum.bodies, ep) - body_score(cur_b, ep))
                         + (goods_score(cur_g + pc_sum.value, ep) - goods_score(cur_g, ep)) + 250;
                if (static_eval + gain < pc_beta) continue;
                ++pc_tried;

                pos.make_move_cached(pcm, state_pool[ply], pc_effs, pc_neff);
#ifdef RITH_HAS_NNUE
                if (cfg.eval_mode == EVAL_NNUE) nnue_acc.mark_dirty(ply + 1);
#endif
                int pscore = -qsearch(pos, -pc_beta, -pc_beta + 1, ply + 1);
                if (pscore >= pc_beta) {
                    owner->tt_.prefetch(pos.st->hash);
                    pscore = -negamax(pos, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, false, true, !cut_node, MOVE_NONE);
                }
                pos.unmake_move();
                if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
                    return 0;
                }
                if (pscore >= pc_beta) {
                    if (cfg.use_tt) {
                        owner->tt_.store(pos.st->hash, pcm, score_to_tt(pscore, ply), static_eval, depth - 3, TT_LOWER);
                    }
                    return pscore;
                }
            }
        }
    }

    // Internal Iterative Reductions (cutNode-aware)
    if (cfg.use_iir && cfg.use_tt && excluded_move.is_none() && depth >= 4 && tt_move.is_none()) {
        if (!cfg.use_cut_lmr || is_pv || cut_node) {
            --depth;
        }
    }

    // Singular Extensions check (non-root, excluded_move empty, deep enough)
    int singular_ext = 0;
    if (cfg.use_se && cfg.use_tt && !is_root && !has_root_excl && excluded_move.is_none()
        && !near_win && depth >= 6 && tt_hit && tt_move
        && std::abs(tte.score) < WIN_BOUND - 100
        && (tte.flag == TT_LOWER || tte.flag == TT_EXACT)
        && tte.depth >= depth - 3
        && ply < std::min(MAX_PLY - 8, root_depth * 2)) {
        int se_beta = score_from_tt(tte.score, ply) - 2 * depth;
        int se_depth = (depth - 1) / 2;
        if (se_beta > -WIN_BOUND + 100 && se_depth >= 1) {
            int se_score = negamax(pos, se_depth, se_beta - 1, se_beta, ply, false, false, cut_node, tt_move);
            pv_len[ply] = ply;
            if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
                return 0;
            }
            if (se_score < se_beta) {
                singular_ext = 1;
            } else if (se_beta >= beta && !is_pv) {
                return se_beta; // Multi-cut
            }
        }
    }

    // Proper-Victory check / threat extension (capped to prevent explosion)
    int check_ext = 0;
    if (cfg.use_threat_ext && in_proper_check && ply < std::min(MAX_PLY - 8, root_depth * 2)) {
        check_ext = 1;
    }

    MovePicker mp(pos, (cfg.use_tt && excluded_move.is_none()) ? tt_move : MOVE_NONE,
                  *heuristics, mp_buf[ply], ply, false,
                  cfg.use_cap_hist, cfg.use_cont_hist, cfg.use_danger_order);

    const StateInfo* st1 = pos.st;
    int prev1_ck = (st1 && st1->moved_pid >= 0 && st1->moved_to >= 0) ? cont_key(st1->moved_pid, st1->moved_to) : -1;
    int prev2_ck = (st1 && st1->prev && st1->prev->moved_pid >= 0 && st1->prev->moved_to >= 0)
        ? cont_key(st1->prev->moved_pid, st1->prev->moved_to) : -1;

    Move best_move = MOVE_NONE;
    int best_score = -INF_SCORE;
    int moves_searched = 0;
    Move quiets_tried[64];
    int n_quiets = 0;
    struct CapTried { int8_t tpid; uint8_t kind; };
    CapTried caps_tried[32];
    int n_caps = 0;

    bool is_cap = false;
    const MoveEffect* effs = nullptr;
    int neff = -1;
    CapSummary csum{};
    Move m;
    while ((m = mp.next_move(is_cap, effs, neff, csum))) {
        if (m == excluded_move) continue;
        if (has_root_excl && owner->is_excluded_root(*this, m)) continue;

        // Late Move Pruning (quiet moves at low depths; never prune enemy-half entries or in proper check!)
        if (cfg.use_lmp && !is_pv && !is_cap && !near_win && depth <= 3
            && std::abs(alpha) < WIN_BOUND) {
            int lmp_limit = (improving ? 8 : 5) + depth * depth * 3;
            bool crosses_enemy = (m.action() != ACT_CAPTURE && is_enemy_half(side, m.to_sq()));
            if (moves_searched >= lmp_limit && !crosses_enemy) {
                continue;
            }
        }

        if (!is_cap && n_quiets < 64) quiets_tried[n_quiets++] = m;
        if (is_cap && csum.primary_tpid >= 0 && n_caps < 32) {
            caps_tried[n_caps++] = {csum.primary_tpid, csum.cap_kind};
        }

        int moved_pid = (m.action() != ACT_CAPTURE) ? pos.board[m.from_sq()] : -1;
        int ext = (m == tt_move && singular_ext > 0) ? singular_ext : check_ext;
        if (ext > 1) ext = 1;
        int new_depth = depth - 1 + ext;

        pos.make_move_cached(m, state_pool[ply], effs, neff);
#ifdef RITH_HAS_NNUE
        if (cfg.eval_mode == EVAL_NNUE) nnue_acc.mark_dirty(ply + 1);
#endif
        owner->tt_.prefetch(pos.st->hash);

        int score = 0;
        bool do_full = true;

        // LMR on quiet late moves (cutNode-aware + continuation history + proper-danger protection)
        if (cfg.use_lmr && depth >= 3 && moves_searched >= (is_pv ? 4 : 2) && !is_cap && !in_proper_check
            && !(proper_danger && is_enemy_half(side, m.to_sq()))) {
            int r = owner->lmr_table_[std::min(depth, 63)][std::min(moves_searched, 63)];
            if (is_pv) --r;
            if (improving) --r;
            if (cfg.use_cut_lmr && !is_pv && cut_node) ++r;
            if (cfg.use_history && moved_pid >= 0) {
                int hs = heuristics->get_history(side, moved_pid, m.to_sq());
                if (cfg.use_cont_hist) {
                    hs += heuristics->get_cont_history(prev1_ck, prev2_ck, cont_key(moved_pid, m.to_sq())) / 2;
                }
                r -= hs / 4096;
            }
            if (r < 0) r = 0;
            if (r > new_depth - 1) r = new_depth - 1;
            if (r < 0) r = 0;

            if (r > 0) {
                score = -negamax(pos, new_depth - r, -alpha - 1, -alpha, ply + 1, false, true, true, MOVE_NONE);
                do_full = (score > alpha);
            }
        }

        if (do_full) {
            if (cfg.use_pvs && moves_searched > 0) {
                score = -negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, false, true, !cut_node, MOVE_NONE);
                if (score > alpha && score < beta) {
                    score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, is_pv, true, false, MOVE_NONE);
                }
            } else {
                score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, is_pv, true, false, MOVE_NONE);
            }
        }

        pos.unmake_move();
        if (owner->stop_.load(std::memory_order_relaxed) || (tid > 0 && owner->helpers_stop_.load(std::memory_order_relaxed))) {
            return 0;
        }

        ++moves_searched;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                pv_table[ply][ply] = m;
                int child_len = pv_len[ply + 1];
                for (int i = ply + 1; i < child_len; ++i) pv_table[ply][i] = pv_table[ply + 1][i];
                pv_len[ply] = child_len;

                if (score >= beta) {
                    int bonus = depth * depth * 16;
                    if (!is_cap && cfg.use_history && ply < MAX_PLY) {
                        if (heuristics->killers[ply][0] != m) {
                            heuristics->killers[ply][1] = heuristics->killers[ply][0];
                            heuristics->killers[ply][0] = m;
                        }
                        if (st1 && st1->moved_pid >= 0 && st1->moved_to >= 0) {
                            heuristics->countermoves[st1->moved_pid][st1->moved_to] = m;
                        }
                        if (moved_pid >= 0) {
                            heuristics->update_history(side, moved_pid, m.to_sq(), bonus);
                            if (cfg.use_cont_hist) {
                                heuristics->update_cont_history(prev1_ck, prev2_ck, cont_key(moved_pid, m.to_sq()), bonus);
                            }
                        }
                        int penalty_count = (n_quiets > 0 && quiets_tried[n_quiets - 1] == m) ? (n_quiets - 1) : n_quiets;
                        for (int q = 0; q < penalty_count; ++q) {
                            int qp = pos.board[quiets_tried[q].from_sq()];
                            int qto = quiets_tried[q].to_sq();
                            heuristics->update_history(side, qp, qto, -bonus / 2);
                            if (cfg.use_cont_hist && qp >= 0) {
                                heuristics->update_cont_history(prev1_ck, prev2_ck, cont_key(qp, qto), -bonus / 2);
                            }
                        }
                    } else if (is_cap && cfg.use_cap_hist) {
                        if (csum.primary_tpid >= 0) {
                            heuristics->update_cap_history(side, csum.primary_tpid, csum.cap_kind, bonus);
                        }
                        int pc = (n_caps > 0 && caps_tried[n_caps - 1].tpid == csum.primary_tpid
                                  && caps_tried[n_caps - 1].kind == csum.cap_kind) ? (n_caps - 1) : n_caps;
                        for (int ci = 0; ci < pc; ++ci) {
                            heuristics->update_cap_history(side, caps_tried[ci].tpid, caps_tried[ci].kind, -bonus / 2);
                        }
                    }
                    break;
                }
            }
        }
    }

    if (moves_searched == 0) {
        if (!excluded_move.is_none() || has_root_excl) return alpha;
        return -(WIN_SCORE - ply);
    }

    if (cfg.use_tt && excluded_move.is_none() && !has_root_excl) {
        TTFlag flag = (best_score <= orig_alpha) ? TT_UPPER
                    : (best_score >= beta)       ? TT_LOWER
                                                 : TT_EXACT;
        owner->tt_.store(pos.st->hash, best_move, score_to_tt(best_score, ply), static_eval, depth, flag);
    }
    return best_score;
}

void Engine::Worker::run_helper(const RootSnapshot& snap, int max_d) {
    reset_counters();
    Position pos = snap.pos;
    int prev_score = 0;
    int start_d = 1 + (tid % 2);
    for (int d = start_d; d <= max_d; ++d) {
        if (owner->stop_.load(std::memory_order_relaxed) || owner->helpers_stop_.load(std::memory_order_relaxed)) break;
        if (d > 2 && ((d + tid) % 3 == 0)) continue; // slight depth diversity across Lazy SMP helpers
        root_depth = d;
        int score = 0;
        if (owner->cfg_.use_aspiration && d >= 4 && std::abs(prev_score) < WIN_BOUND - 100) {
            int delta = 55 + (tid & 3) * 15;
            int alpha = std::max(-INF_SCORE, prev_score - delta);
            int beta = std::min(INF_SCORE, prev_score + delta);
            while (true) {
                score = negamax(pos, d, alpha, beta, 0, true, true, false, MOVE_NONE);
                if (owner->stop_.load(std::memory_order_relaxed) || owner->helpers_stop_.load(std::memory_order_relaxed)) break;
                if (score <= alpha) {
                    alpha = (score <= -WIN_BOUND) ? -INF_SCORE : std::max(-INF_SCORE, alpha - delta);
                    delta *= 2;
                } else if (score >= beta) {
                    beta = (score >= WIN_BOUND) ? INF_SCORE : std::min(INF_SCORE, beta + delta);
                    delta *= 2;
                } else {
                    break;
                }
                if (delta > 4000) {
                    score = negamax(pos, d, -INF_SCORE, INF_SCORE, 0, true, true, false, MOVE_NONE);
                    break;
                }
            }
        } else {
            score = negamax(pos, d, -INF_SCORE, INF_SCORE, 0, true, true, false, MOVE_NONE);
        }
        prev_score = score;
    }
    flush_nodes();
}

void Engine::emit_info_line(const Position& pos, int depth, int multipv_idx, bool show_multipv,
                            const PVLine& line, uint64_t nodes, uint64_t qnodes,
                            int64_t elapsed_ms, std::mutex* io_mutex) const {
    uint64_t nps = elapsed_ms > 0 ? (nodes * 1000ULL) / static_cast<uint64_t>(elapsed_ms) : nodes * 1000ULL;
    std::ostringstream oss;
    oss << "info depth " << depth;
    if (show_multipv) oss << " multipv " << (multipv_idx + 1);
    oss << " score cp " << line.score
        << " nodes " << nodes
        << " qnodes " << qnodes
        << " nps " << nps
        << " time " << elapsed_ms
        << " hashfull " << tt_.hashfull()
        << " pv";

    Position copy = pos;
    StateInfo tmp_st[MAX_PLY];
    for (size_t i = 0; i < line.pv.size() && i < 16; ++i) {
        Move pm = line.pv[i];
        if (!is_pseudo_move_legal(copy, pm)) break;
        oss << " " << copy.move_to_notation(pm);
        copy.make_move(pm, tmp_st[i]);
    }
    if (io_mutex) {
        std::lock_guard<std::mutex> lk(*io_mutex);
        std::cout << oss.str() << std::endl;
    } else {
        std::cout << oss.str() << std::endl;
    }
}

SearchResult Engine::search(Position& pos, const SearchLimits& limits) {
    stop_.store(false, std::memory_order_relaxed);
    helpers_stop_.store(false, std::memory_order_relaxed);
    ponder_.store(limits.ponder, std::memory_order_relaxed);
    shared_nodes_.store(0, std::memory_order_relaxed);
    infinite_ = limits.infinite;
    hard_time_ms_ = limits.infinite ? 0 : limits.movetime_ms;
    max_nodes_ = limits.infinite ? 0 : limits.max_nodes;
    start_time_ = std::chrono::steady_clock::now();

    if (cfg_.use_tt) tt_.new_search();
    ensure_workers(cfg_.threads);

    SearchResult res;
    if (pos.st->outcome.status != STATUS_ONGOING) return res;

    Move root_legal[MAX_MOVES];
    int n_legal = generate_all_moves(pos, root_legal);
    if (n_legal == 0) return res;

    int k_pv = std::min(cfg_.multipv, n_legal);
    int max_d = std::min(limits.max_depth, MAX_PLY - 4);
    if (limits.infinite && max_d < MAX_PLY - 4) max_d = MAX_PLY - 4;

    // Prepare helper thread snapshots & launch Lazy SMP workers if Threads > 1
    std::vector<RootSnapshot> helper_snaps;
    std::vector<std::thread> helper_threads;
    if (cfg_.threads > 1) {
        helper_snaps.resize(static_cast<size_t>(cfg_.threads - 1));
        helper_threads.reserve(static_cast<size_t>(cfg_.threads - 1));
        for (int t = 1; t < cfg_.threads; ++t) {
            workers_[t]->reset_counters();
            helper_snaps[static_cast<size_t>(t - 1)].capture(pos);
            helper_threads.emplace_back([this, t, &helper_snaps, max_d]() {
                workers_[t]->run_helper(helper_snaps[static_cast<size_t>(t - 1)], max_d);
            });
        }
    }

    Worker& w0 = *workers_[0];
    w0.reset_counters();
    std::vector<int> prev_scores(static_cast<size_t>(k_pv), 0);
    std::vector<PVLine> completed_lines;

    auto collect_totals = [&](uint64_t& nodes_out, uint64_t& qnodes_out, uint64_t& hits_out) {
        w0.flush_nodes();
        nodes_out = 0;
        qnodes_out = 0;
        hits_out = 0;
        for (int t = 0; t < cfg_.threads; ++t) {
            nodes_out += workers_[t]->local_nodes;
            qnodes_out += workers_[t]->local_qnodes;
            hits_out += workers_[t]->local_tt_hits;
        }
    };

    for (int d = 1; d <= max_d; ++d) {
        w0.root_depth = d;
        w0.root_excluded.clear();
        std::vector<PVLine> depth_lines;
        depth_lines.reserve(static_cast<size_t>(k_pv));
        bool depth_aborted = false;

        for (int pvi = 0; pvi < k_pv; ++pvi) {
            int score = 0;
            int prev_s = prev_scores[static_cast<size_t>(pvi)];
            if (cfg_.use_aspiration && k_pv == 1 && d >= 4 && std::abs(prev_s) < WIN_BOUND - 100) {
                int delta = 55;
                int alpha = std::max(-INF_SCORE, prev_s - delta);
                int beta = std::min(INF_SCORE, prev_s + delta);
                while (true) {
                    score = w0.negamax(pos, d, alpha, beta, 0, true, true, false, MOVE_NONE);
                    if (stop_.load(std::memory_order_relaxed)) break;
                    if (score <= alpha) {
                        alpha = (score <= -WIN_BOUND) ? -INF_SCORE : std::max(-INF_SCORE, alpha - delta);
                        delta *= 2;
                    } else if (score >= beta) {
                        beta = (score >= WIN_BOUND) ? INF_SCORE : std::min(INF_SCORE, beta + delta);
                        delta *= 2;
                    } else {
                        break;
                    }
                    if (delta > 4000) {
                        score = w0.negamax(pos, d, -INF_SCORE, INF_SCORE, 0, true, true, false, MOVE_NONE);
                        break;
                    }
                }
            } else {
                score = w0.negamax(pos, d, -INF_SCORE, INF_SCORE, 0, true, true, false, MOVE_NONE);
            }

            if (stop_.load(std::memory_order_relaxed) && d > 1) {
                depth_aborted = true;
                break;
            }

            PVLine line;
            line.score = score;
            for (int i = 0; i < w0.pv_len[0]; ++i) line.pv.push_back(w0.pv_table[0][i]);
            if (!line.pv.empty()) line.best_move = line.pv[0];
            if (!line.best_move.is_none()) w0.root_excluded.push_back(line.best_move);
            depth_lines.push_back(std::move(line));
            if (stop_.load(std::memory_order_relaxed)) break;
        }

        if (depth_aborted) break;
        if (depth_lines.empty()) break;

        if (k_pv > 1) {
            std::stable_sort(depth_lines.begin(), depth_lines.end(),
                             [](const PVLine& a, const PVLine& b) { return a.score > b.score; });
        }

        for (size_t i = 0; i < depth_lines.size(); ++i) {
            prev_scores[i] = depth_lines[i].score;
        }
        completed_lines = depth_lines;

        uint64_t tnodes = 0, tqnodes = 0, thits = 0;
        collect_totals(tnodes, tqnodes, thits);
        auto now = std::chrono::steady_clock::now();
        int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();

        res.depth = d;
        res.score = completed_lines[0].score;
        res.best_move = completed_lines[0].best_move;
        res.pv = completed_lines[0].pv;
        res.multipv = completed_lines;
        res.nodes = tnodes;
        res.qnodes = tqnodes;
        res.tt_hits = thits;
        res.elapsed_ms = elapsed;

        if (!limits.silent) {
            for (size_t i = 0; i < completed_lines.size(); ++i) {
                emit_info_line(pos, d, static_cast<int>(i), cfg_.multipv > 1,
                               completed_lines[i], tnodes, tqnodes, elapsed, limits.io_mutex);
            }
        }

        if (!limits.infinite && !ponder_.load(std::memory_order_relaxed)
            && k_pv == 1 && std::abs(res.score) >= WIN_BOUND && d >= 1) {
            int dist = WIN_SCORE - std::abs(res.score);
            if (dist <= d) break;
        }
        if (stop_.load(std::memory_order_relaxed)) break;
    }

    // In UCI `go infinite` / `ponder`, never return bestmove before `stop` (or `ponderhit` completion)
    if (limits.infinite || ponder_.load(std::memory_order_relaxed)) {
        helpers_stop_.store(true, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lk(wait_mu_);
        wait_cv_.wait(lk, [&]() {
            return stop_.load(std::memory_order_relaxed)
                || (!limits.infinite && !ponder_.load(std::memory_order_relaxed));
        });
    }

    helpers_stop_.store(true, std::memory_order_relaxed);
    for (auto& th : helper_threads) {
        if (th.joinable()) th.join();
    }

    uint64_t tnodes = 0, tqnodes = 0, thits = 0;
    collect_totals(tnodes, tqnodes, thits);
    auto end_t = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_t - start_time_).count();
    res.nodes = tnodes;
    res.qnodes = tqnodes;
    res.tt_hits = thits;

    if (res.best_move.is_none() && n_legal > 0) {
        res.best_move = root_legal[0];
    }
    return res;
}

} // namespace rith
