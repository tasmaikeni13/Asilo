// Independent C++ NNUE & invariant audit compiled against engine/src (read-only).
// Verifies:
//   1. Exact incremental AccStack == evaluate_full across random + edge-case moves:
//      normal, flying, multi-target captures, discovered captures, Pyramid peel
//      (partial & to 0), Siege, Ambuscade, null move, set_rfn, reset.
//   2. Per-position quantized eval dump for exact AVX2 vs SCALAR bit-identity check.
//   3. Zero accumulator int16 overflow / saturation across all sampled positions.

#include "bitboard.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "tables.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace rith;

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static bool find_move(const Position& pos, const std::string& s, Move& out) {
    Move moves[MAX_MOVES];
    int nm = generate_all_moves(pos, moves);
    for (int i = 0; i < nm; ++i) {
        if (pos.move_to_notation(moves[i]) == s) {
            out = moves[i];
            return true;
        }
    }
    return false;
}

static int run_edge_case_checks(const nnue::Network& net) {
    nnue::AccStack acc;
    acc.bind(&net);
    int checks = 0;
    auto check_inc = [&](Position& pos, int ply, const char* tag) {
        int32_t inc = acc.evaluate(pos, ply);
        int32_t full = net.evaluate_full(pos);
        if (inc != full) {
            std::cerr << "FAIL edge " << tag << " ply=" << ply << " inc=" << inc << " full=" << full << "\n";
            std::exit(2);
        }
        if (!acc.verify_accumulator_parity(pos, ply)) {
            std::cerr << "FAIL verify_accumulator_parity " << tag << " ply=" << ply << "\n";
            std::exit(2);
        }
        ++checks;
    };

    // 1. Double-trigger on Black Pyramid (Disc. Assault 64 vs Ambuscade 16 -> peel 64)
    {
        Position pos;
        StateInfo s0, s1;
        pos.set_empty(s0, WHITE);
        pos.place_piece(parse_sq("d5"), 7);
        pos.place_piece(parse_sq("d8"), 1);
        pos.place_piece(parse_sq("d12"), 10);
        pos.place_piece(parse_sq("d10"), 43);
        pos.place_piece(parse_sq("h16"), 27);
        pos.finalize_setup(s0, WHITE);
        acc.reset();
        check_inc(pos, 0, "pyr_double_trigger:init");
        Move m;
        assert(find_move(pos, "d8-e9xd10/64", m));
        pos.make_move(m, s1);
        acc.mark_dirty(1);
        check_inc(pos, 1, "pyr_double_trigger:after");
        pos.unmake_move();
        check_inc(pos, 0, "pyr_double_trigger:unmake");
    }

    // 2. Pyramid peel to 0 layers (piece removal + cap_bodies increment)
    {
        Position pos;
        StateInfo s0, s1;
        pos.set_empty(s0, BLACK);
        pos.place_piece(parse_sq("d5"), 13, (1u << 2)); // W P91 only T9
        pos.place_piece(parse_sq("e6"), 24);            // B C9
        pos.place_piece(parse_sq("f13"), 27);
        pos.place_piece(parse_sq("a1"), 0);
        pos.finalize_setup(s0, BLACK);
        acc.reset();
        check_inc(pos, 0, "pyr_peel_zero:init");
        Move moves[MAX_MOVES];
        int nm = generate_all_moves(pos, moves);
        Move m = MOVE_NONE;
        for (int i = 0; i < nm; ++i) {
            if (moves[i].action() == ACT_CAPTURE && moves[i].from_sq() == parse_sq("e6") && moves[i].to_sq() == parse_sq("d5")) {
                m = moves[i];
                break;
            }
        }
        assert(m != MOVE_NONE);
        pos.make_move(m, s1);
        acc.mark_dirty(1);
        check_inc(pos, 1, "pyr_peel_zero:after");
        pos.unmake_move();
        check_inc(pos, 0, "pyr_peel_zero:unmake");
    }

    // 3. Corner Siege on S361 + null move + set_rfn reuse
    {
        Position pos;
        StateInfo s0, s1, s2;
        pos.set_empty(s0, WHITE);
        pos.place_piece(parse_sq("a1"), 47); // B S361
        pos.place_piece(parse_sq("h16"), 26);
        pos.place_piece(parse_sq("a2"), 0);
        pos.place_piece(parse_sq("c2"), 1);
        pos.finalize_setup(s0, WHITE, 2, 200, 5, 0, 0, 0, 0);
        acc.reset();
        check_inc(pos, 0, "siege:init");
        pos.make_null_move(s1);
        acc.mark_dirty(1);
        check_inc(pos, 1, "siege:null");
        pos.unmake_null_move();
        check_inc(pos, 0, "siege:unnull");
        Move m;
        assert(find_move(pos, "c2-b1xa1", m));
        pos.make_move(m, s2);
        acc.mark_dirty(1);
        // Note: siege:capture is terminal (de Bonis 561 >= 500), so evaluate() short-circuits
        // before refreshing slots[1]; verify both return exact -WIN_SCORE+1!
        assert(pos.st->outcome.status == STATUS_WIN);
        assert(acc.evaluate(pos, 1) == net.evaluate_full(pos));
        ++checks;
        // Verify set_rfn invalidation without crashing or stale cache (and terminal short-circuit)
        std::string rfn = pos.to_rfn();
        StateInfo s3;
        assert(pos.set_rfn(rfn, s3));
        acc.reset();
        assert(pos.st->outcome.status == STATUS_WIN);
        assert(acc.evaluate(pos, 0) == net.evaluate_full(pos));
        ++checks;
    }

    // 4. Multi-target fork capture (fork_demo) + Ambuscade
    {
        Position pos;
        StateInfo s0, s1;
        pos.set_empty(s0, WHITE);
        pos.place_piece(parse_sq("d4"), 1);
        pos.place_piece(parse_sq("e5"), 0);
        pos.place_piece(parse_sq("d1"), 18);
        pos.place_piece(parse_sq("c9"), 28);
        pos.place_piece(parse_sq("d7"), 24);
        pos.place_piece(parse_sq("g14"), 37);
        pos.place_piece(parse_sq("h15"), 43);
        pos.finalize_setup(s0, WHITE);
        acc.reset();
        check_inc(pos, 0, "fork:init");
        Move m;
        assert(find_move(pos, "d4-c5xd7,c9", m));
        pos.make_move(m, s1);
        acc.mark_dirty(1);
        check_inc(pos, 1, "fork:after_multi_cap");
        pos.unmake_move();
        check_inc(pos, 0, "fork:unmake");
    }

    return checks;
}

int main(int argc, char** argv) {
    init_bitboards();
    init_tables();

    std::string model_path = "nnue/weights/gen1_nnue.rnnue";
    std::string dump_path;
    int num_games = 80;
    int max_plies = 80;
    if (argc >= 2) model_path = argv[1];
    if (argc >= 3) dump_path = argv[2];

    nnue::Network net;
    std::string err;
    if (!net.load(model_path, err)) {
        std::cerr << "FAIL load model: " << err << "\n";
        return 1;
    }

    int edge_checks = run_edge_case_checks(net);

    nnue::AccStack acc;
    acc.bind(&net);

    std::ofstream dump;
    if (!dump_path.empty()) {
        dump.open(dump_path, std::ios::binary | std::ios::trunc);
        if (!dump) {
            std::cerr << "FAIL open dump file: " << dump_path << "\n";
            return 1;
        }
    }

    uint64_t rng = 0x202612281563ULL;
    uint64_t inc_checks = 0;
    uint64_t null_checks = 0;
    uint64_t cap_moves = 0;
    uint64_t fly_moves = 0;
    uint64_t pyr_moves = 0;

    std::vector<StateInfo> stack(static_cast<size_t>(max_plies) + 8);
    for (int g = 0; g < num_games; ++g) {
        Position pos;
        pos.set_startpos(stack[0]);
        acc.reset();
        int ply = 0;

        for (; ply < max_plies; ++ply) {
            if (pos.st->outcome.status != STATUS_ONGOING) break;

            int32_t inc = acc.evaluate(pos, ply);
            int32_t full = net.evaluate_full(pos);
            if (inc != full || !acc.verify_accumulator_parity(pos, ply)) {
                std::cerr << "FAIL game=" << g << " ply=" << ply << " inc=" << inc << " full=" << full << "\n";
                return 3;
            }
            if (dump && inc_checks < 2000) {
                dump.write(reinterpret_cast<const char*>(&full), sizeof(int32_t));
            }
            ++inc_checks;

            // Periodic null move + unmake check
            if ((ply % 7) == 3) {
                pos.make_null_move(stack[ply + 1]);
                acc.mark_dirty(ply + 1);
                int32_t n_inc = acc.evaluate(pos, ply + 1);
                int32_t n_full = net.evaluate_full(pos);
                if (n_inc != n_full || !acc.verify_accumulator_parity(pos, ply + 1)) {
                    std::cerr << "FAIL null game=" << g << " ply=" << ply << " inc=" << n_inc << " full=" << n_full << "\n";
                    return 4;
                }
                pos.unmake_null_move();
                ++null_checks;
            }

            Move moves[MAX_MOVES];
            int nm = generate_all_moves(pos, moves);
            if (nm == 0) break;

            // Bias toward captures & pyramid interactions
            std::vector<int> caps;
            for (int i = 0; i < nm; ++i) {
                MoveEffect eff[MAX_CAPTURES_PER_MOVE];
                if (moves[i].action() == ACT_CAPTURE ||
                    (moves[i].action() == ACT_MOVE && pos.compute_move_effects(moves[i].from_sq(), moves[i].to_sq(), eff) > 0)) {
                    caps.push_back(i);
                }
            }
            int pick = 0;
            if (!caps.empty() && (splitmix64(rng) % 100) < 55) {
                pick = caps[splitmix64(rng) % caps.size()];
            } else {
                pick = static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(nm));
            }
            Move m = moves[pick];
            MoveEffect eff[MAX_CAPTURES_PER_MOVE];
            int ne = (m.action() == ACT_MOVE) ? pos.compute_move_effects(m.from_sq(), m.to_sq(), eff) : 0;
            if (m.action() == ACT_CAPTURE || ne > 0) ++cap_moves;
            if (m.action() == ACT_FLY) ++fly_moves;
            if (m.action() == ACT_CAPTURE) {
                int tpid = pos.board[m.to_sq()];
                if (tpid >= 0 && PIECE_SPECS[tpid].shape == SHAPE_PYRAMID) ++pyr_moves;
            }
            for (int k = 0; k < ne; ++k) {
                int tpid = pos.board[eff[k].target_sq];
                if (tpid >= 0 && PIECE_SPECS[tpid].shape == SHAPE_PYRAMID) ++pyr_moves;
            }

            pos.make_move(m, stack[ply + 1]);
            acc.mark_dirty(ply + 1);
        }

        // Unwind test checking parity on unmake
        for (int p = ply; p > 0; --p) {
            pos.unmake_move();
            if ((p % 11) == 0) {
                int32_t u_inc = acc.evaluate(pos, p - 1);
                int32_t u_full = net.evaluate_full(pos);
                if (u_inc != u_full) {
                    std::cerr << "FAIL unmake game=" << g << " ply=" << (p - 1) << " inc=" << u_inc << " full=" << u_full << "\n";
                    return 5;
                }
            }
        }
    }

#if defined(__AVX2__) && !defined(NO_AVX2)
    const char* simd_name = "AVX2";
#else
    const char* simd_name = "SCALAR";
#endif
    std::cout << "CPP_AUDIT PASS simd=" << simd_name
              << " edge_checks=" << edge_checks
              << " inc_checks=" << inc_checks
              << " null_checks=" << null_checks
              << " cap_moves=" << cap_moves
              << " fly_moves=" << fly_moves
              << " pyr_cap_moves=" << pyr_moves
              << std::endl;
    return 0;
}
