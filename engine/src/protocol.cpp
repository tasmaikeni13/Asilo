#include "protocol.h"
#include "eval.h"
#include "eval_params.h"
#include "movegen.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace rith {

uint64_t perft(Position& pos, int depth, StateInfo* pool) {
    if (depth < 0) return 0;
    if (depth == 0) return 1;
    if (pos.st->outcome.status != STATUS_ONGOING) return 0;
    Move moves[MAX_MOVES];
    int nm = generate_all_moves(pos, moves);
    if (depth == 1) return static_cast<uint64_t>(nm);
    uint64_t total = 0;
    for (int i = 0; i < nm; ++i) {
        pos.make_move(moves[i], pool[depth]);
        total += perft(pos, depth - 1, pool);
        pos.unmake_move();
    }
    return total;
}

static bool find_move_by_notation(const Position& pos, const std::string& not_str, Move& out) {
    Move moves[MAX_MOVES];
    int nm = generate_all_moves(pos, moves);
    for (int i = 0; i < nm; ++i) {
        if (pos.move_to_notation(moves[i]) == not_str) {
            out = moves[i];
            return true;
        }
    }
    return false;
}

static bool setup_named_preset(Position& pos, StateInfo& root, const std::string& name) {
    if (name == "startpos") {
        pos.set_startpos(root);
        return true;
    }
    if (name == "fork_demo") {
        pos.set_empty(root, WHITE);
        pos.place_piece(parse_sq("d4"), 1);   // W C4
        pos.place_piece(parse_sq("e5"), 0);   // W C2
        pos.place_piece(parse_sq("d1"), 18);  // W S45
        pos.place_piece(parse_sq("c9"), 28);  // B T12
        pos.place_piece(parse_sq("d7"), 24);  // B C9
        pos.place_piece(parse_sq("g14"), 37); // B S66
        pos.place_piece(parse_sq("h15"), 43); // B P190
        pos.finalize_setup(root, WHITE);
        return true;
    }
    return false;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static void print_line(std::mutex& io_mutex, const std::string& line) {
    std::lock_guard<std::mutex> lk(io_mutex);
    std::cout << line << std::endl;
}

static void print_state_json_summary(const Position& pos, std::mutex& io_mutex) {
    Move moves[MAX_MOVES];
    int nm = generate_all_moves(pos, moves);
    std::ostringstream oss;
    char hbuf[20];
    std::snprintf(hbuf, sizeof(hbuf), "%016llx", static_cast<unsigned long long>(pos.st->hash));
    oss << "{\"hash\":\"" << hbuf
        << "\",\"rfn\":\"" << json_escape(pos.to_rfn())
        << "\",\"side\":\"" << (pos.side_to_move == WHITE ? "white" : "black")
        << "\",\"bodies\":[" << static_cast<int>(pos.st->cap_bodies[0]) << "," << static_cast<int>(pos.st->cap_bodies[1]) << "]"
        << ",\"value\":[" << pos.st->cap_value[0] << "," << pos.st->cap_value[1] << "]"
        << ",\"digits\":[" << pos.st->cap_digits[0] << "," << pos.st->cap_digits[1] << "]"
        << ",\"quiet\":" << pos.st->no_capture_plies
        << ",\"status\":" << static_cast<int>(pos.st->outcome.status)
        << ",\"winner\":" << static_cast<int>(pos.st->outcome.winner)
        << ",\"category\":" << static_cast<int>(pos.st->outcome.category)
        << ",\"tier\":" << static_cast<int>(pos.st->outcome.tier)
        << ",\"moves\":[";
    for (int i = 0; i < nm; ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(pos.move_to_notation(moves[i])) << "\"";
    }
    oss << "]}";
    print_line(io_mutex, oss.str());
}

static bool load_custom_position(Position& pos, StateInfo& root, std::istringstream& iss) {
    std::string side_s, wb_s, wv_s, wd_s, bb_s, bv_s, bd_s, qp_s, cnt_s;
    if (!(iss >> side_s >> wb_s >> wv_s >> wd_s >> bb_s >> bv_s >> bd_s >> qp_s >> cnt_s)) {
        return false;
    }
    int side = WHITE;
    if (side_s == "w" || side_s == "white") side = WHITE;
    else if (side_s == "b" || side_s == "black") side = BLACK;
    else return false;

    int wb = 0, wv = 0, wd = 0, bb = 0, bv = 0, bd = 0, qp = 0, cnt = 0;
    if (!parse_int_strict(wb_s, wb) || wb < 0 || wb > 255) return false;
    if (!parse_int_strict(wv_s, wv) || wv < 0 || wv > 65535) return false;
    if (!parse_int_strict(wd_s, wd) || wd < 0 || wd > 65535) return false;
    if (!parse_int_strict(bb_s, bb) || bb < 0 || bb > 255) return false;
    if (!parse_int_strict(bv_s, bv) || bv < 0 || bv > 65535) return false;
    if (!parse_int_strict(bd_s, bd) || bd < 0 || bd > 65535) return false;
    if (!parse_int_strict(qp_s, qp) || qp < 0 || qp > 32767) return false;
    if (!parse_int_strict(cnt_s, cnt) || cnt < 0 || cnt > NUM_PIECES) return false;

    pos.set_empty(root, side);
    bool used_pid[NUM_PIECES] = {};
    bool used_sq[NUM_SQUARES] = {};
    for (int i = 0; i < cnt; ++i) {
        std::string pid_s, sq_s, mask_s;
        if (!(iss >> pid_s >> sq_s >> mask_s)) return false;
        int pid = -1, sq = -1, mask = -1;
        if (!parse_int_strict(pid_s, pid) || pid < 0 || pid >= NUM_PIECES) return false;
        if (!parse_int_strict(sq_s, sq) || sq < 0 || sq >= NUM_SQUARES) return false;
        if (!parse_int_strict(mask_s, mask) || mask < 0 || mask > 255) return false;
        if (used_pid[pid] || used_sq[sq]) return false;
        const auto& ps = PIECE_SPECS[pid];
        if (ps.shape == SHAPE_PYRAMID) {
            if (mask != 255 && (mask == 0 || (mask & ~static_cast<int>(ps.full_mask)) != 0)) {
                return false;
            }
        } else {
            if (mask != 0 && mask != 255) return false;
        }
        used_pid[pid] = true;
        used_sq[sq] = true;
        pos.place_piece(sq, pid, static_cast<uint8_t>(mask));
    }
    pos.finalize_setup(root, side, wb, wv, wd, bb, bv, bd, qp);
    return true;
}

static bool parse_eval_mode_str(const std::string& val, EvalMode& out) {
    if (val == "classical" || val == "full") { out = EVAL_CLASSICAL; return true; }
    if (val == "classical_orig" || val == "orig") { out = EVAL_CLASSICAL_ORIG; return true; }
    if (val == "nnue") { out = EVAL_NNUE; return true; }
    if (val == "material") { out = EVAL_MATERIAL_ONLY; return true; }
    return false;
}

void run_bench(const SearchConfig& cfg, int depth, const std::string& eval_file) {
    std::vector<std::vector<std::string>> lines = {
        {},
        {"c4-d5", "f13-e12", "d5-e6", "e12-d11", "f4-g5", "c13-b12"},
        {"b3~c5", "b14~c12", "d4-c5", "e13-d12", "g3-g5", "a14-a12"},
        {"c4-b5", "d13-c12", "e4-d5", "f13-e12", "a3-a5", "h14-h12", "b5-c6", "c12-b11"},
        {"g3~f5", "g14~f12", "f4-e5", "c13-d12", "c4-d5", "d13-e12", "d5-c6", "e12-f11"},
        {"a3~b5", "h14~g12", "b3~d4", "b14~d13", "c4-b5", "f13-g12"},
    };

    Engine engine;
    if (!eval_file.empty()) {
        std::string err;
        if (!engine.load_nnue(eval_file, err)) {
            std::cout << "error invalid_eval_file " << err << std::endl;
            return;
        }
    }
    engine.apply_config(cfg);

    uint64_t total_nodes = 0;
    uint64_t total_qnodes = 0;
    int64_t total_ms = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (size_t idx = 0; idx < lines.size(); ++idx) {
        engine.new_game();
        Position pos;
        std::vector<StateInfo> stack(256);
        pos.set_startpos(stack[0]);
        int sp = 1;
        for (const auto& not_str : lines[idx]) {
            Move m;
            if (!find_move_by_notation(pos, not_str, m)) break;
            pos.make_move(m, stack[sp++]);
        }
        SearchLimits lim;
        lim.max_depth = depth;
        lim.silent = true;
        SearchResult sr = engine.search(pos, lim);
        total_nodes += sr.nodes;
        total_qnodes += sr.qnodes;
        std::cout << "bench[" << idx << "] depth=" << sr.depth
                  << " score=" << sr.score
                  << " nodes=" << sr.nodes
                  << " best=" << pos.move_to_notation(sr.best_move)
                  << " ms=" << sr.elapsed_ms << std::endl;
    }
    auto t1 = std::chrono::steady_clock::now();
    total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    uint64_t nps = total_ms > 0 ? (total_nodes * 1000ULL) / static_cast<uint64_t>(total_ms) : total_nodes * 1000ULL;
    std::cout << "BENCH_TOTAL nodes=" << total_nodes
              << " qnodes=" << total_qnodes
              << " time_ms=" << total_ms
              << " nps=" << nps << std::endl;
}

void run_protocol(const SearchConfig& initial_cfg, const std::string& initial_eval_file) {
    Engine engine;
    if (!initial_eval_file.empty()) {
        std::string err;
        if (!engine.load_nnue(initial_eval_file, err)) {
            std::cout << "error invalid_eval_file " << err << std::endl;
        }
    }
    engine.apply_config(initial_cfg);

    Position pos;
    std::deque<StateInfo> stack;
    stack.emplace_back();
    pos.set_startpos(stack.back());

    std::mutex io_mutex;
    std::thread search_thread;
    std::atomic<bool> searching{false};

    auto stop_and_join = [&]() {
        if (search_thread.joinable()) {
            engine.stop();
            search_thread.join();
        }
        searching.store(false, std::memory_order_relaxed);
    };

    auto wait_and_join = [&]() {
        if (search_thread.joinable()) {
            search_thread.join();
        }
        searching.store(false, std::memory_order_relaxed);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "quit") {
            stop_and_join();
            break;
        } else if (cmd == "stop") {
            stop_and_join();
        } else if (cmd == "ponderhit") {
            engine.ponderhit();
        } else if (cmd == "id" || cmd == "uci") {
            print_line(io_mutex,
                "id name Asilo 3.5\n"
                "id author Antigravity\n"
                "option name Preset type combo default full var baseline var tt_pvs var pruning var full var classical var classical_orig var nnue\n"
                "option name Hash type spin default 32 min 1 max 4096\n"
                "option name Threads type spin default 1 min 1 max 64\n"
                "option name MultiPV type spin default 1 min 1 max 32\n"
                "option name EvalMode type combo default nnue var classical var classical_orig var nnue var material\n"
                "option name UseNNUE type check default true\n"
                "option name EvalFile type string default nnue/weights/gen3_5_nnue.rnnue\n"
                "option name EvalParamsFile type string default <empty>\n"
                "option name UseSE type check default false\n"
                "option name UseProbCut type check default true\n"
                "option name UseThreatExt type check default false\n"
                "option name UseCapHist type check default true\n"
                "option name UseContHist type check default false\n"
                "option name UseCutLMR type check default false\n"
                "option name UseDangerOrder type check default false\n"
                "option name Clear Hash type button\n"
                "uciok");
        } else if (cmd == "isready") {
            // Immediate UCI response without blocking on active search
            print_line(io_mutex, "readyok");
        } else if (cmd == "setoption") {
            std::string kw1;
            if (!(iss >> kw1) || kw1 != "name") {
                print_line(io_mutex, "error invalid_setoption");
                continue;
            }
            std::string rest;
            std::getline(iss, rest);
            rest = trim_str(rest);
            if (rest == "Clear Hash") {
                stop_and_join();
                engine.new_game();
                continue;
            }
            size_t vpos = rest.find(" value ");
            std::string name, val;
            if (vpos == std::string::npos) {
                print_line(io_mutex, "error invalid_setoption");
                continue;
            }
            name = trim_str(rest.substr(0, vpos));
            val = trim_str(rest.substr(vpos + 7));
            if (name.empty()) {
                print_line(io_mutex, "error invalid_setoption");
                continue;
            }

            stop_and_join();
            SearchConfig cfg = engine.config();
            if (name == "Preset") {
                if (val == "baseline") cfg = SearchConfig::preset_baseline();
                else if (val == "tt_pvs") cfg = SearchConfig::preset_tt_pvs();
                else if (val == "pruning") cfg = SearchConfig::preset_pruning();
                else if (val == "full") {
                    cfg = SearchConfig::preset_full();
                    cfg.eval_mode = engine.has_nnue() ? EVAL_NNUE : EVAL_CLASSICAL;
                } else if (val == "classical") {
                    cfg = SearchConfig::preset_full();
                    cfg.eval_mode = EVAL_CLASSICAL;
                } else if (val == "classical_orig") {
                    cfg = SearchConfig::preset_classical_orig();
                } else if (val == "nnue") {
                    if (!engine.has_nnue()) {
                        print_line(io_mutex, "error nnue_not_loaded");
                        continue;
                    }
                    cfg = SearchConfig::preset_nnue();
                } else {
                    print_line(io_mutex, "error unknown_preset " + val);
                    continue;
                }
                cfg.hash_mb = engine.config().hash_mb;
                cfg.threads = engine.config().threads;
                cfg.multipv = engine.config().multipv;
            } else if (name == "Hash") {
                int mb = 0;
                if (!parse_int_strict(val, mb) || mb < 1 || mb > 4096) {
                    print_line(io_mutex, "error invalid_hash " + val);
                    continue;
                }
                cfg.hash_mb = static_cast<size_t>(mb);
            } else if (name == "Threads") {
                int th = 0;
                if (!parse_int_strict(val, th) || th < 1 || th > 64) {
                    print_line(io_mutex, "error invalid_threads " + val);
                    continue;
                }
                cfg.threads = th;
            } else if (name == "MultiPV") {
                int mpv = 0;
                if (!parse_int_strict(val, mpv) || mpv < 1 || mpv > 32) {
                    print_line(io_mutex, "error invalid_multipv " + val);
                    continue;
                }
                cfg.multipv = mpv;
            } else if (name == "EvalMode") {
                EvalMode em = EVAL_CLASSICAL;
                if (!parse_eval_mode_str(val, em)) {
                    print_line(io_mutex, "error invalid_eval_mode " + val);
                    continue;
                }
                if (em == EVAL_NNUE && !engine.has_nnue()) {
                    print_line(io_mutex, "error nnue_not_loaded");
                    continue;
                }
                cfg.eval_mode = em;
            } else if (name == "UseNNUE") {
                if (val == "true" || val == "1") {
                    if (!engine.has_nnue()) {
                        print_line(io_mutex, "error nnue_not_loaded");
                        continue;
                    }
                    cfg.eval_mode = EVAL_NNUE;
                } else if (val == "false" || val == "0") {
                    if (cfg.eval_mode == EVAL_NNUE) cfg.eval_mode = EVAL_CLASSICAL;
                } else {
                    print_line(io_mutex, "error invalid_use_nnue " + val);
                    continue;
                }
            } else if (name == "EvalFile") {
                if (val.empty() || val == "<empty>") {
                    engine.clear_nnue();
                    if (cfg.eval_mode == EVAL_NNUE) cfg.eval_mode = EVAL_CLASSICAL;
                } else {
                    std::string err;
                    if (!engine.load_nnue(val, err)) {
                        print_line(io_mutex, "error invalid_eval_file " + err);
                        continue;
                    }
                }
            } else if (name == "EvalParamsFile") {
                if (val.empty() || val == "<empty>") {
                    cfg.eval_params = DEFAULT_EVAL_PARAMS;
                } else {
                    EvalParams loaded{};
                    std::string err;
                    if (!load_eval_params_file(val, loaded, err)) {
                        print_line(io_mutex, "error invalid_eval_params " + err);
                        continue;
                    }
                    cfg.eval_params = loaded;
                }
            } else if (name == "UseSE" || name == "UseProbCut" || name == "UseThreatExt"
                       || name == "UseCapHist" || name == "UseContHist"
                       || name == "UseCutLMR" || name == "UseDangerOrder") {
                bool bv = false;
                if (val == "true" || val == "1") bv = true;
                else if (val == "false" || val == "0") bv = false;
                else {
                    print_line(io_mutex, "error invalid_bool " + val);
                    continue;
                }
                if (name == "UseSE") cfg.use_se = bv;
                else if (name == "UseProbCut") cfg.use_probcut = bv;
                else if (name == "UseThreatExt") cfg.use_threat_ext = bv;
                else if (name == "UseCapHist") cfg.use_cap_hist = bv;
                else if (name == "UseContHist") cfg.use_cont_hist = bv;
                else if (name == "UseCutLMR") cfg.use_cut_lmr = bv;
                else if (name == "UseDangerOrder") cfg.use_danger_order = bv;
            } else {
                print_line(io_mutex, "error unknown_option " + name);
                continue;
            }
            engine.apply_config(cfg);
        } else if (cmd == "newgame" || cmd == "ucinewgame") {
            stop_and_join();
            engine.new_game();
            stack.clear();
            stack.emplace_back();
            pos.set_startpos(stack.back());
        } else if (cmd == "position") {
            stop_and_join();
            std::string sub;
            if (!(iss >> sub)) {
                print_line(io_mutex, "error missing_position");
                continue;
            }
            Position tmp_pos;
            std::deque<StateInfo> tmp_stack;
            tmp_stack.emplace_back();
            if (sub == "startpos") {
                tmp_pos.set_startpos(tmp_stack.back());
            } else if (sub == "rfn") {
                std::string f1, f2, f3, f4, f5, f6, f7;
                if (!(iss >> f1 >> f2 >> f3 >> f4 >> f5 >> f6 >> f7)) {
                    print_line(io_mutex, "error invalid_rfn");
                    continue;
                }
                std::string rfn = f1 + " " + f2 + " " + f3 + " " + f4 + " " + f5 + " " + f6 + " " + f7;
                if (!tmp_pos.set_rfn(rfn, tmp_stack.back())) {
                    print_line(io_mutex, "error invalid_rfn");
                    continue;
                }
            } else if (sub == "custom") {
                if (!load_custom_position(tmp_pos, tmp_stack.back(), iss)) {
                    print_line(io_mutex, "error invalid_custom");
                    continue;
                }
            } else if (!setup_named_preset(tmp_pos, tmp_stack.back(), sub)) {
                print_line(io_mutex, "error unknown_position " + sub);
                continue;
            }
            std::string tok;
            bool ok = true;
            if (iss >> tok) {
                if (tok != "moves") {
                    print_line(io_mutex, std::string("error ") + (sub == "rfn" ? "invalid_rfn" : "invalid_position"));
                    continue;
                }
                std::string mstr;
                while (iss >> mstr) {
                    Move m;
                    if (tmp_pos.st->outcome.status != STATUS_ONGOING || !find_move_by_notation(tmp_pos, mstr, m)) {
                        print_line(io_mutex, "error illegal_move " + mstr);
                        ok = false;
                        break;
                    }
                    tmp_stack.emplace_back();
                    tmp_pos.make_move(m, tmp_stack.back());
                }
            }
            if (!ok) continue;
            stack = std::move(tmp_stack);
            pos = tmp_pos;
        } else if (cmd == "rfn") {
            stop_and_join();
            print_line(io_mutex, pos.to_rfn());
        } else if (cmd == "state") {
            stop_and_join();
            print_state_json_summary(pos, io_mutex);
        } else if (cmd == "eval") {
            stop_and_join();
            print_line(io_mutex, "eval cp " + std::to_string(engine.eval_position(pos)));
        } else if (cmd == "d") {
            stop_and_join();
            std::ostringstream oss;
            oss << pos.to_ascii()
                << "Hash: " << std::hex << pos.st->hash << std::dec
                << " Side: " << (pos.side_to_move == WHITE ? "W" : "B")
                << " Bodies: " << static_cast<int>(pos.st->cap_bodies[0]) << ":" << static_cast<int>(pos.st->cap_bodies[1])
                << " Value: " << pos.st->cap_value[0] << ":" << pos.st->cap_value[1];
            print_line(io_mutex, oss.str());
        } else if (cmd == "perft") {
            stop_and_join();
            std::string dstr, extra;
            int depth = 1;
            if (iss >> dstr) {
                if (!parse_int_strict(dstr, depth) || (iss >> extra)) {
                    print_line(io_mutex, "error invalid_depth " + dstr);
                    continue;
                }
            }
            if (depth < 0 || depth > MAX_PERFT_DEPTH) {
                print_line(io_mutex, "error invalid_depth " + std::to_string(depth));
                continue;
            }
            std::vector<StateInfo> pool(static_cast<size_t>(depth) + 2);
            auto t0 = std::chrono::steady_clock::now();
            uint64_t n = perft(pos, depth, pool.data());
            auto t1 = std::chrono::steady_clock::now();
            int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            uint64_t nps = ms > 0 ? (n * 1000ULL) / static_cast<uint64_t>(ms) : n * 1000ULL;
            std::ostringstream oss;
            oss << "perft " << depth << " nodes " << n << " time " << ms << " nps " << nps;
            print_line(io_mutex, oss.str());
        } else if (cmd == "go") {
            SearchLimits lim;
            int64_t wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
            std::string tok;
            bool bad = false;
            while (iss >> tok) {
                std::string vstr;
                if (tok == "depth") {
                    int d = 0;
                    if (!(iss >> vstr) || !parse_int_strict(vstr, d) || d < 1 || d > MAX_PLY) {
                        print_line(io_mutex, "error invalid_go depth");
                        bad = true;
                        break;
                    }
                    lim.max_depth = d;
                } else if (tok == "movetime") {
                    int64_t mt = 0;
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, mt) || mt < 0) {
                        print_line(io_mutex, "error invalid_go movetime");
                        bad = true;
                        break;
                    }
                    lim.movetime_ms = mt;
                } else if (tok == "nodes") {
                    int64_t mn = 0;
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, mn) || mn < 0) {
                        print_line(io_mutex, "error invalid_go nodes");
                        bad = true;
                        break;
                    }
                    lim.max_nodes = mn;
                } else if (tok == "infinite") {
                    lim.infinite = true;
                } else if (tok == "ponder") {
                    lim.ponder = true;
                } else if (tok == "wtime") {
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, wtime) || wtime < 0) {
                        print_line(io_mutex, "error invalid_go wtime"); bad = true; break;
                    }
                } else if (tok == "btime") {
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, btime) || btime < 0) {
                        print_line(io_mutex, "error invalid_go btime"); bad = true; break;
                    }
                } else if (tok == "winc") {
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, winc) || winc < 0) {
                        print_line(io_mutex, "error invalid_go winc"); bad = true; break;
                    }
                } else if (tok == "binc") {
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, binc) || binc < 0) {
                        print_line(io_mutex, "error invalid_go binc"); bad = true; break;
                    }
                } else if (tok == "movestogo") {
                    if (!(iss >> vstr) || !parse_i64_strict(vstr, movestogo) || movestogo < 1) {
                        print_line(io_mutex, "error invalid_go movestogo"); bad = true; break;
                    }
                } else {
                    print_line(io_mutex, "error invalid_go " + tok);
                    bad = true;
                    break;
                }
            }
            if (bad) continue;

            if (!lim.infinite && lim.movetime_ms == 0 && (wtime > 0 || btime > 0)) {
                int64_t my_t = (pos.side_to_move == WHITE) ? wtime : btime;
                int64_t my_inc = (pos.side_to_move == WHITE) ? winc : binc;
                int64_t div = movestogo > 0 ? movestogo : 30;
                int64_t alloc = my_t / div + (my_inc * 3) / 4;
                if (alloc > my_t - 50) alloc = std::max<int64_t>(10, my_t - 50);
                lim.movetime_ms = std::max<int64_t>(10, alloc);
            }

            stop_and_join();
            if (pos.st->outcome.status != STATUS_ONGOING) {
                int score = 0;
                if (pos.st->outcome.status == STATUS_WIN) {
                    score = (pos.st->outcome.winner == pos.side_to_move) ? WIN_SCORE : -WIN_SCORE;
                }
                std::ostringstream oss;
                oss << "bestmove none score " << score << " depth 0 nodes 0 time 0";
                print_line(io_mutex, oss.str());
                continue;
            }

            lim.io_mutex = &io_mutex;
            RootSnapshot snap;
            snap.capture(pos);
            searching.store(true, std::memory_order_relaxed);
            search_thread = std::thread([&engine, &io_mutex, &searching, snap = std::move(snap), lim]() mutable {
                SearchResult sr = engine.search(snap.pos, lim);
                std::ostringstream oss;
                oss << "bestmove " << snap.pos.move_to_notation(sr.best_move)
                    << " score " << sr.score
                    << " depth " << sr.depth
                    << " nodes " << sr.nodes
                    << " time " << sr.elapsed_ms;
                print_line(io_mutex, oss.str());
                searching.store(false, std::memory_order_relaxed);
            });
        } else if (cmd == "bench") {
            stop_and_join();
            std::string dstr, extra;
            int depth = 5;
            if (iss >> dstr) {
                if (!parse_int_strict(dstr, depth) || (iss >> extra)) {
                    print_line(io_mutex, "error invalid_depth " + dstr);
                    continue;
                }
            }
            if (depth < 1 || depth > MAX_PLY - 4) {
                print_line(io_mutex, "error invalid_depth " + std::to_string(depth));
                continue;
            }
            run_bench(engine.config(), depth);
        }
    }

    // On stdin EOF (without explicit quit), let an active finite search finish cleanly before exit
    wait_and_join();
}

} // namespace rith
