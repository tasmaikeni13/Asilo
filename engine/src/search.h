#pragma once

#include "eval.h"
#include "eval_params.h"
#include "movepicker.h"
#include "position.h"
#include "tt.h"

#ifdef RITH_HAS_NNUE
#include "nnue.h"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rith {

struct SearchConfig {
    bool use_tt = true;
    bool use_pvs = true;
    bool use_aspiration = true;
    bool use_nmp = true;
    bool use_rfp = true;
    bool use_razoring = true;
    bool use_lmr = true;
    bool use_lmp = true;
    bool use_iir = true;
    bool use_history = true;
    bool use_qsearch = true;
    // Phase 4 search upgrades (defaults set to verified Elo-positive subset from #31/#35)
    bool use_se = false;
    bool use_probcut = true;
    bool use_threat_ext = false;
    bool use_cap_hist = true;
    bool use_cont_hist = false;
    bool use_cut_lmr = false;
    bool use_danger_order = false;

    EvalMode eval_mode = EVAL_CLASSICAL;
    EvalParams eval_params = DEFAULT_EVAL_PARAMS;
    size_t hash_mb = 32;
    int threads = 1;
    int multipv = 1;

    static SearchConfig preset_baseline();
    static SearchConfig preset_tt_pvs();
    static SearchConfig preset_pruning();
    static SearchConfig preset_full();
    static SearchConfig preset_classical_orig();
    static SearchConfig preset_nnue();
};

struct SearchLimits {
    int max_depth = 64;
    int64_t movetime_ms = 0;  // 0 = unlimited
    int64_t max_nodes = 0;    // 0 = unlimited
    bool infinite = false;
    bool ponder = false;
    bool silent = false;
    std::mutex* io_mutex = nullptr;
};

struct PVLine {
    Move best_move = MOVE_NONE;
    int score = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    uint64_t tt_hits = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
    std::vector<PVLine> multipv;
};

// Utility: deep-copy a Position together with its StateInfo history tail (for repetition safety across threads).
struct RootSnapshot {
    std::vector<StateInfo> chain;
    Position pos{};
    void capture(const Position& src);
};

class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void apply_config(const SearchConfig& cfg);
    const SearchConfig& config() const noexcept { return cfg_; }
    void set_eval_params(const EvalParams& p);
    void new_game();

    bool load_nnue(const std::string& path, std::string& err);
    void clear_nnue();
    bool has_nnue() const noexcept;
    std::string nnue_info() const;
#ifdef RITH_HAS_NNUE
    const nnue::Network* nnue_network() const noexcept { return nnue_net_.get(); }
#endif

    SearchResult search(Position& pos, const SearchLimits& limits);
    void stop() noexcept;
    void ponderhit() noexcept;

    int eval_position(const Position& pos) const noexcept;

private:
    struct Worker {
        int tid = 0;
        Engine* owner = nullptr;
        std::unique_ptr<SearchHeuristics> heuristics;
        std::unique_ptr<MovePickerBuf[]> mp_buf;
        int static_eval_stack[MAX_PLY + 4]{};
        Move pv_table[MAX_PLY + 4][MAX_PLY + 4]{};
        int pv_len[MAX_PLY + 4]{};
        StateInfo state_pool[MAX_PLY + 16]{};

        uint64_t local_nodes = 0;
        uint64_t local_qnodes = 0;
        uint64_t local_tt_hits = 0;
        uint64_t flushed_nodes = 0;
        int root_depth = 0;
        std::vector<Move> root_excluded;
#ifdef RITH_HAS_NNUE
        nnue::AccStack nnue_acc;
#endif

        Worker(int id, Engine* eng);
        void clear();
        void reset_counters() noexcept;
        void flush_nodes() noexcept;
        bool check_limits() noexcept;
        int eval_pos(const Position& pos, int ply) noexcept;
        int qsearch(Position& pos, int alpha, int beta, int ply);
        int negamax(Position& pos, int depth, int alpha, int beta, int ply,
                    bool is_pv, bool allow_null, bool cut_node, Move excluded_move);
        void run_helper(const RootSnapshot& snap, int max_d);
    };

    SearchConfig cfg_;
    TranspositionTable tt_;
    std::vector<std::unique_ptr<Worker>> workers_;

    std::atomic<bool> stop_{false};
    std::atomic<bool> helpers_stop_{false};
    std::atomic<bool> ponder_{false};
    std::atomic<uint64_t> shared_nodes_{0};
    int64_t hard_time_ms_ = 0;
    int64_t max_nodes_ = 0;
    bool infinite_ = false;
    std::chrono::steady_clock::time_point start_time_;
    std::mutex wait_mu_;
    std::condition_variable wait_cv_;

    int lmr_table_[64][64]{};

#ifdef RITH_HAS_NNUE
    std::unique_ptr<nnue::Network> nnue_net_;
#endif

    void init_lmr();
    void ensure_workers(int n);
    bool is_excluded_root(const Worker& w, Move m) const noexcept;
    void emit_info_line(const Position& pos, int depth, int multipv_idx, bool show_multipv,
                        const PVLine& line, uint64_t nodes, uint64_t qnodes,
                        int64_t elapsed_ms, std::mutex* io_mutex) const;
};

} // namespace rith
