#include "bitboard.h"
#include "eval.h"
#include "eval_params.h"
#include "protocol.h"
#include "tables.h"

#ifdef RITH_HAS_DATAGEN
#include "datagen.h"
#endif

#ifdef RITH_HAS_NNUE
#include "nnue.h"
#endif

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

static std::string find_default_nnue(const char* argv0) {
    namespace fs = std::filesystem;
    std::vector<fs::path> cands;
    for (const char* name : {"gen3_5_nnue.rnnue", "gen3_nnue.rnnue", "gen2_nnue.rnnue", "gen1_nnue.rnnue"}) {
        cands.push_back(fs::path("nnue") / "weights" / name);
        if (argv0 && argv0[0]) {
            std::error_code ec;
            fs::path exe_dir = fs::absolute(fs::path(argv0), ec).parent_path();
            if (!ec && !exe_dir.empty()) {
                cands.push_back(exe_dir / ".." / ".." / "nnue" / "weights" / name);
                cands.push_back(exe_dir / ".." / "nnue" / "weights" / name);
            }
        }
    }
    for (const auto& p : cands) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return p.string();
    }
    return {};
}

static bool parse_eval_mode_cli(const std::string& val, rith::EvalMode& out) {
    if (val == "classical" || val == "full") { out = rith::EVAL_CLASSICAL; return true; }
    if (val == "classical_orig" || val == "orig") { out = rith::EVAL_CLASSICAL_ORIG; return true; }
    if (val == "nnue") { out = rith::EVAL_NNUE; return true; }
    if (val == "material") { out = rith::EVAL_MATERIAL_ONLY; return true; }
    return false;
}

int main(int argc, char** argv) {
    rith::init_bitboards();
    rith::init_tables();

    if (argc >= 2 && std::string(argv[1]) == "--datagen") {
#ifdef RITH_HAS_DATAGEN
        return rith::run_datagen(argc, argv);
#else
        std::cout << "error datagen_not_compiled" << std::endl;
        return 1;
#endif
    }

    rith::SearchConfig cfg = rith::SearchConfig::preset_full();
    std::string eval_file;
    std::string eval_params_file;
    bool eval_mode_explicit = false;
    bool mode_bench = false;
    int bench_depth = 5;
    bool mode_perft = false;
    int perft_depth = 3;
    bool mode_eval_dump = false;
    std::string eval_dump_rfn = "startpos";
    bool mode_parity = false;
    std::string parity_path;
    bool mode_dump_params = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--bench") {
            mode_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!rith::parse_int_strict(argv[++i], bench_depth) || bench_depth < 1 || bench_depth > rith::MAX_PLY - 4) {
                    std::cout << "error invalid_depth " << argv[i] << std::endl;
                    return 1;
                }
            }
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string preset = argv[++i];
                if (preset == "baseline") { cfg = rith::SearchConfig::preset_baseline(); eval_mode_explicit = true; }
                else if (preset == "tt_pvs") { cfg = rith::SearchConfig::preset_tt_pvs(); eval_mode_explicit = true; }
                else if (preset == "pruning") { cfg = rith::SearchConfig::preset_pruning(); eval_mode_explicit = true; }
                else if (preset == "full") { cfg = rith::SearchConfig::preset_full(); }
                else if (preset == "classical") { cfg = rith::SearchConfig::preset_full(); cfg.eval_mode = rith::EVAL_CLASSICAL; eval_mode_explicit = true; }
                else if (preset == "classical_orig") { cfg = rith::SearchConfig::preset_classical_orig(); eval_mode_explicit = true; }
                else if (preset == "nnue") { cfg = rith::SearchConfig::preset_nnue(); eval_mode_explicit = true; }
                else {
                    std::cout << "error unknown_preset " << preset << std::endl;
                    return 1;
                }
            }
        } else if (arg == "--perft") {
            mode_perft = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!rith::parse_int_strict(argv[++i], perft_depth) || perft_depth < 0 || perft_depth > rith::MAX_PERFT_DEPTH) {
                    std::cout << "error invalid_depth " << argv[i] << std::endl;
                    return 1;
                }
            }
        } else if (arg == "--eval-mode" && i + 1 < argc) {
            if (!parse_eval_mode_cli(argv[++i], cfg.eval_mode)) {
                std::cout << "error invalid_eval_mode " << argv[i] << std::endl;
                return 1;
            }
            eval_mode_explicit = true;
        } else if (arg == "--eval-file" && i + 1 < argc) {
            eval_file = argv[++i];
        } else if (arg == "--eval-params" && i + 1 < argc) {
            eval_params_file = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            int th = 1;
            if (!rith::parse_int_strict(argv[++i], th) || th < 1 || th > 64) {
                std::cout << "error invalid_threads " << argv[i] << std::endl;
                return 1;
            }
            cfg.threads = th;
        } else if (arg == "--multipv" && i + 1 < argc) {
            int mpv = 1;
            if (!rith::parse_int_strict(argv[++i], mpv) || mpv < 1 || mpv > 32) {
                std::cout << "error invalid_multipv " << argv[i] << std::endl;
                return 1;
            }
            cfg.multipv = mpv;
        } else if (arg == "--hash" && i + 1 < argc) {
            int mb = 32;
            if (!rith::parse_int_strict(argv[++i], mb) || mb < 1 || mb > 4096) {
                std::cout << "error invalid_hash " << argv[i] << std::endl;
                return 1;
            }
            cfg.hash_mb = static_cast<size_t>(mb);
        } else if (arg == "--eval-dump") {
            mode_eval_dump = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                eval_dump_rfn = argv[++i];
            }
        } else if (arg == "--dump-params") {
            mode_dump_params = true;
        } else if (arg == "--nnue-parity" && i + 1 < argc) {
            mode_parity = true;
            parity_path = argv[++i];
        } else if (arg == "--no-se") { cfg.use_se = false; }
        else if (arg == "--no-probcut") { cfg.use_probcut = false; }
        else if (arg == "--no-threat-ext") { cfg.use_threat_ext = false; }
        else if (arg == "--no-cap-hist") { cfg.use_cap_hist = false; }
        else if (arg == "--no-cont-hist") { cfg.use_cont_hist = false; }
        else if (arg == "--no-cut-lmr") { cfg.use_cut_lmr = false; }
        else if (arg == "--no-danger-order") { cfg.use_danger_order = false; }
        else {
            std::cout << "error unknown_arg " << arg << std::endl;
            return 1;
        }
    }

    if (!eval_params_file.empty()) {
        std::string err;
        if (!rith::load_eval_params_file(eval_params_file, cfg.eval_params, err)) {
            std::cout << "error invalid_eval_params " << err << std::endl;
            return 1;
        }
    }

    if (mode_dump_params) {
        std::cout << rith::dump_eval_params(cfg.eval_params);
        return 0;
    }

    if (mode_eval_dump) {
        rith::Position pos;
        rith::StateInfo root;
        if (eval_dump_rfn == "startpos") {
            pos.set_startpos(root);
        } else if (!pos.set_rfn(eval_dump_rfn, root)) {
            std::cout << "error invalid_rfn" << std::endl;
            return 1;
        }
        std::cout << rith::dump_eval_breakdown(pos, cfg.eval_params);
        return 0;
    }

    if (mode_parity) {
#ifdef RITH_HAS_NNUE
        rith::nnue::Network net;
        if (!eval_file.empty()) {
            std::string err;
            if (!net.load(eval_file, err)) {
                std::cout << "error invalid_eval_file " << err << std::endl;
                return 1;
            }
        }
        return rith::nnue::run_parity_cli(net, parity_path);
#else
        std::cout << "error nnue_not_compiled" << std::endl;
        return 1;
#endif
    }

    if (mode_perft) {
        rith::Position pos;
        rith::StateInfo root;
        std::vector<rith::StateInfo> pool(static_cast<size_t>(perft_depth) + 2);
        pos.set_startpos(root);
        auto t0 = std::chrono::steady_clock::now();
        uint64_t n = rith::perft(pos, perft_depth, pool.data());
        auto t1 = std::chrono::steady_clock::now();
        int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        uint64_t nps = ms > 0 ? (n * 1000ULL) / static_cast<uint64_t>(ms) : n * 1000ULL;
        std::cout << "perft " << perft_depth << " nodes " << n << " time_ms " << ms << " nps " << nps << std::endl;
        return 0;
    }

    if (mode_bench) {
#ifdef RITH_HAS_NNUE
        if (eval_file.empty() && (!eval_mode_explicit || cfg.eval_mode == rith::EVAL_NNUE)) {
            std::string def_net = find_default_nnue(argv[0]);
            if (!def_net.empty()) {
                eval_file = def_net;
                if (!eval_mode_explicit) cfg.eval_mode = rith::EVAL_NNUE;
            }
        }
#endif
        rith::run_bench(cfg, bench_depth, eval_file);
        return 0;
    }

#ifdef RITH_HAS_NNUE
    if (eval_file.empty() && (!eval_mode_explicit || cfg.eval_mode == rith::EVAL_NNUE)) {
        std::string def_net = find_default_nnue(argv[0]);
        if (!def_net.empty()) {
            eval_file = def_net;
            if (!eval_mode_explicit) cfg.eval_mode = rith::EVAL_NNUE;
        }
    }
#endif
    rith::run_protocol(cfg, eval_file);
    return 0;
}
