#pragma once

#include "movegen.h"
#include "position.h"

namespace rith {

constexpr int HIST_MAX = 16384;
constexpr int CONT_SQ_BUCKETS = 8; // to_sq >> 4 (2-rank bands; preserves White/Black half boundary!)
constexpr int CONT_SIZE = NUM_PIECES * CONT_SQ_BUCKETS; // 384

inline int cont_key(int pid, int to_sq) noexcept {
    return pid * CONT_SQ_BUCKETS + (to_sq >> 4);
}

struct SearchHeuristics {
    Move killers[MAX_PLY][2]{};
    Move countermoves[NUM_PIECES][NUM_SQUARES]{};
    int16_t history[2][NUM_PIECES][NUM_SQUARES]{};
    int16_t cap_history[2][NUM_PIECES][6]{};
    int16_t cont_hist1[CONT_SIZE][CONT_SIZE]{}; // 1-ply opponent (pid, band) -> my (pid, band)
    int16_t cont_hist2[CONT_SIZE][CONT_SIZE]{}; // 2-ply own (pid, band) -> my (pid, band)

    void clear();
    void update_history(int color, int pid, int to_sq, int bonus) noexcept;
    int get_history(int color, int pid, int to_sq) const noexcept;

    void update_cap_history(int color, int target_pid, int cap_kind, int bonus) noexcept;
    int get_cap_history(int color, int target_pid, int cap_kind) const noexcept;

    void update_cont_history(int prev1_key, int prev2_key, int curr_key, int bonus) noexcept;
    int get_cont_history(int prev1_key, int prev2_key, int curr_key) const noexcept;
};

struct MovePickerBuf {
    Move caps[MAX_MOVES];
    CapSummary cap_sum[MAX_MOVES];
    int cap_scores[MAX_MOVES];
    Move quiets[MAX_MOVES];
    int quiet_scores[MAX_MOVES];
    MoveEffect eff_buf[MAX_CACHED_EFFS][MAX_CAPTURES_PER_MOVE];
    MoveEffect tt_effs[MAX_CAPTURES_PER_MOVE];
};

// Heap-buffered single-pass MovePicker: eliminates redundant compute_move_effects()
// across movegen / scoring / qsearch / make_move and avoids stack recursion bloat.
class MovePicker {
public:
    MovePicker(const Position& pos, Move tt_move, const SearchHeuristics& h,
               MovePickerBuf& buf, int ply, bool qsearch_only_caps,
               bool use_cap_hist = true, bool use_cont_hist = true,
               bool use_danger_order = true) noexcept;

    Move next_move(bool& out_is_capture,
                   const MoveEffect*& out_effs, int& out_neff,
                   CapSummary& out_sum) noexcept;

    // Convenience overload when caller doesn't need cached effects
    Move next_move(bool& out_is_capture) noexcept {
        const MoveEffect* effs = nullptr;
        int neff = -1;
        CapSummary sum{};
        return next_move(out_is_capture, effs, neff, sum);
    }

private:
    enum Stage : int {
        ST_TT = 0,
        ST_GEN_CAPS = 1,
        ST_CAPS = 2,
        ST_QUIETS = 3,
        ST_DONE = 4
    };

    const Position& pos_;
    const SearchHeuristics& h_;
    MovePickerBuf& buf_;
    Move tt_move_;
    Move k0_, k1_, cm_;
    int prev1_key_ = -1;
    int prev2_key_ = -1;
    int stage_ = ST_TT;
    bool qsearch_ = false;
    bool use_cap_hist_ = true;
    bool use_cont_hist_ = true;
    bool use_danger_order_ = true;
    bool quiets_scored_ = false;

    int cap_count_ = 0;
    int cap_idx_ = 0;
    int quiet_count_ = 0;
    int quiet_idx_ = 0;

    int score_capture(Move m, const CapSummary& s) const noexcept;
    int score_quiet(Move m) const noexcept;
    int pick_best_cap() noexcept;
    Move pick_best_quiet() noexcept;
};

} // namespace rith
