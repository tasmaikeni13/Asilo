// Standalone exact classical-eval feature extractor for GPU Texel tuning.
// Reads .rbin v1, verifies exact reconstruction vs rith::evaluate(EVAL_CLASSICAL_ORIG),
// and writes compact .tbin binary directly readable by nnue/texel_tune.py.

#include "../engine/src/bitboard.h"
#include "../engine/src/eval.h"
#include "../engine/src/eval_params.h"
#include "../engine/src/position.h"
#include "../engine/src/tables.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace rith;

#pragma pack(push, 1)
struct RbinHeader {
    char magic[4];
    uint32_t version;
    uint32_t record_size;
    uint32_t flags;
    uint64_t num_records;
    uint64_t num_games;
    uint64_t seed;
    uint32_t nodes_per_move;
    uint16_t rand_plies_min;
    uint16_t rand_plies_max;
    uint32_t eval_tag;
    uint8_t reserved[12];
};
static_assert(sizeof(RbinHeader) == 64);

struct RbinRecord {
    uint32_t game_id;
    uint16_t ply;
    uint8_t stm;
    uint8_t outcome;
    int16_t score_cp;
    uint8_t win_kind;
    uint8_t pos_flags;
    uint8_t sq[48];
    uint8_t w_pyr_mask;
    uint8_t b_pyr_mask;
    uint8_t cap_bodies[2];
    uint16_t cap_value[2];
    uint8_t quiet_clock;
    uint8_t cap_digits[2];
    uint8_t pad;
};
static_assert(sizeof(RbinRecord) == 72);

// Linear feature indices (STM POV: coeff = side(stm) - side(opp))
// 0..6   : body_score[1..7]
// 7      : goods_lin  (g/100.0)
// 8      : goods_quad (g^2/14000.0)
// 9..13  : eh_vers[0..4] (multiplied by eh_vers_mult * vers_k)
// 14..18 : home_adv_vers[0..4] (sum(adv)/1200.0, multiplied by home_adv_vers_num * vers_k)
// 19     : circle_val
// 20     : triangle_val
// 21     : square_val
// 22     : ws153_val
// 23     : pyr_base
// 24     : pyr_layer_scale (layers / full_layers)
// 25     : pyr_shape_bonus
// 26     : pyr_black_fortress
// 27     : eh_base
// 28     : eh_adv_mult (sum(adv - 8))
// 29     : siege_penalty      (already negated for defender so score += p * feat)
// 30     : lib1_penalty       (already negated)
// 31     : edge_adj_penalty   (already negated)
// 32     : big_corner_penalty (already negated)
// 33     : big_edge_penalty   (already negated)
// 34     : center_inner
// 35     : center_mid
// 36     : mob_weight
// 37     : tempo (+1.0)
constexpr int NUM_LIN_FEATS = 38;

struct ThreatFeat {
    uint8_t active;   // 1 if valid threat
    uint8_t b_from;   // attacker cur_b
    uint8_t b_to;     // cur_b + bodies
    uint8_t pyr_hit;  // 1 if pyramid hit
    uint16_t g_from;  // attacker cur_g
    uint16_t g_to;    // cur_g + hval
};
static_assert(sizeof(ThreatFeat) == 8);

struct TexelSampleHeader {
    char magic[4]; // "TXEL"
    uint32_t version;
    uint32_t num_samples;
    uint32_t num_triads;
    uint32_t num_lin_feats;
    uint32_t reserved[3];
};
static_assert(sizeof(TexelSampleHeader) == 32);

struct TexelSample {
    uint32_t game_id;
    int16_t score_stm_cp;
    uint8_t wdl_stm_x2; // 0=loss, 1=draw, 2=win
    uint8_t pad;
    float const_bias;   // e.g. +25000 if stm already >= 500 goods / 8 bodies
    float lin[NUM_LIN_FEATS];
    // 4 threat slots: [0]=opp attacks stm (max), [1]=opp attacks stm (sec),
    //                 [2]=stm attacks opp (max), [3]=stm attacks opp (sec)
    // Wait: defender=stm means penalty subtracts from stm score (-); defender=opp adds (+).
    ThreatFeat thr[4];
};

struct TriadEntry {
    uint32_t sample_idx;
    int8_t sign; // +1 if stm, -1 if opp
    uint8_t counts[6]; // ap_ext, ap_mid, gp_ext, gp_mid, hp_ext, hp_mid
    uint8_t pad;
};
static_assert(sizeof(TriadEntry) == 12);
#pragma pack(pop)

static inline int vers_bucket(int val) noexcept {
    if (val <= 12) return 0;
    if (val <= 25) return 1;
    if (val <= 49) return 2;
    if (val <= 81) return 3;
    return 4;
}

static inline int is_exact_sqrt_local(int prod) noexcept {
    int r = static_cast<int>(std::sqrt(static_cast<double>(prod)) + 0.5);
    return (r * r == prod) ? r : 0;
}

static inline void extract_triad_counts(int a, int b, const uint8_t alive_val[362], uint8_t c[6]) noexcept {
    std::memset(c, 0, 6);
    if (a <= 0 || b <= 0 || a >= b) return;
    int d = b - a;
    if (b + d <= 361 && alive_val[b + d]) ++c[0];
    if (a - d >= 1 && alive_val[a - d]) ++c[0];
    if (((a + b) & 1) == 0) {
        int mid = (a + b) >> 1;
        if (mid > a && mid < b && alive_val[mid]) ++c[1];
    }
    int bb = b * b;
    if (bb % a == 0) {
        int v = bb / a;
        if (v > b && v <= 361 && alive_val[v]) ++c[2];
    }
    int aa = a * a;
    if (aa % b == 0) {
        int v = aa / b;
        if (v >= 1 && v < a && alive_val[v]) ++c[2];
    }
    int r = is_exact_sqrt_local(a * b);
    if (r > a && r < b && r <= 361 && alive_val[r]) ++c[3];

    int ab = a * b;
    int den1 = 2 * a - b;
    if (den1 > 0 && ab % den1 == 0) {
        int v = ab / den1;
        if (v >= 1 && v <= 361 && v != a && v != b && alive_val[v]) ++c[4];
    }
    int den2 = 2 * b - a;
    if (den2 > 0 && ab % den2 == 0) {
        int v = ab / den2;
        if (v >= 1 && v <= 361 && v != a && v != b && alive_val[v]) ++c[4];
    }
    int two_ab = 2 * ab;
    if (two_ab % (a + b) == 0) {
        int v = two_ab / (a + b);
        if (v > a && v < b && v <= 361 && alive_val[v]) ++c[5];
    }
}

static void extract_hanging_side(const Position& pos, int defender, float sign,
                                 float lin[NUM_LIN_FEATS],
                                 ThreatFeat& out_max, ThreatFeat& out_sec) noexcept {
    int attacker = other_color(defender);
    int cur_b = pos.st->cap_bodies[attacker];
    int cur_g = pos.st->cap_value[attacker];
    const EvalParams& p = ORIG_EVAL_PARAMS;

    int max_gain = 0, sec_gain = 0;
    out_max = ThreatFeat{};
    out_sec = ThreatFeat{};

    Bitboard def = pos.occ_color[defender];
    while (def) {
        int sq = def.pop_lsb();
        int pid = pos.board[sq];
        const auto& ps = PIECE_SPECS[pid];
        bool is_pyr = (ps.shape == SHAPE_PYRAMID);
        int val = pos.piece_value(pid);

        int piece_max = 0;
        ThreatFeat best_tf{};
        auto note_hit = [&](int hval, int bodies, bool pyr_hit) noexcept {
            int gain = (body_score(cur_b + bodies, p) - body_score(cur_b, p))
                     + (goods_score(cur_g + hval, p) - goods_score(cur_g, p))
                     + (pyr_hit ? p.pyr_hit_bonus : 0);
            if (gain > 25000) gain = 25000;
            if (gain > piece_max) {
                piece_max = gain;
                best_tf.active = 1;
                best_tf.b_from = static_cast<uint8_t>(std::min(8, cur_b));
                best_tf.b_to = static_cast<uint8_t>(std::min(8, cur_b + bodies));
                best_tf.pyr_hit = pyr_hit ? 1 : 0;
                best_tf.g_from = static_cast<uint16_t>(std::min(65535, cur_g));
                best_tf.g_to = static_cast<uint16_t>(std::min(65535, cur_g + hval));
            }
        };

        int total_sides = ORTH1_COUNT[sq];
        int enemy_adj = (ORTH1_MASK[sq] & pos.occ_color[attacker]).popcount();
        int free_or_ally = total_sides - enemy_adj;
        int risk_scale = 1 + (val >= 150 ? 3 : (val >= 60 ? 2 : (val >= 25 ? 1 : 0)));

        if (free_or_ally == 0) {
            note_hit(val, 1, is_pyr);
            lin[29] -= sign;
        } else if (free_or_ally == 1) {
            lin[30] -= sign * static_cast<float>(risk_scale);
        } else if (enemy_adj >= 1 && total_sides <= 3) {
            lin[31] -= sign * static_cast<float>(enemy_adj * risk_scale);
        }
        if (val >= 150 && total_sides == 2) lin[32] -= sign;
        else if (val >= 150 && total_sides == 3) lin[33] -= sign;

        uint16_t mval[2]; uint8_t mwh[2]; uint8_t mli[2];
        int d = 0;
        auto check_ray = [&](int asq) noexcept {
            if (asq < 0 || d < 2 || !pos.occ_color[attacker].test(asq)) return;
            int av[7], na = pos.active_values(pos.board[asq], av);
            for (int k = 0; k < na; ++k) {
                int nm = pos.matching_values(pid, av[k] * d, mval, mwh, mli);
                for (int t = 0; t < nm; ++t) note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), is_pyr);
                if (av[k] % d == 0) {
                    nm = pos.matching_values(pid, av[k] / d, mval, mwh, mli);
                    for (int t = 0; t < nm; ++t) note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), is_pyr);
                }
            }
        };
        check_ray(first_north(sq, pos.occ_all, d));
        check_ray(first_south(sq, pos.occ_all, d));
        check_ray(first_east(sq, pos.occ_all, d));
        check_ray(first_west(sq, pos.occ_all, d));

        Bitboard reach = pos.attackers_reaching_normal(sq, attacker);
        if (reach) {
            int rsq[16], nr = 0;
            while (reach && nr < 16) rsq[nr++] = reach.pop_lsb();
            for (int i = 0; i < nr; ++i) {
                int v1[7], n1 = pos.active_values(pos.board[rsq[i]], v1);
                for (int k = 0; k < n1; ++k) {
                    int nm = pos.matching_values(pid, v1[k], mval, mwh, mli);
                    for (int t = 0; t < nm; ++t) note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), is_pyr);
                }
                for (int j = i + 1; j < nr; ++j) {
                    int v2[7], n2 = pos.active_values(pos.board[rsq[j]], v2);
                    for (int pv = 0; pv < n1; ++pv) {
                        for (int qv = 0; qv < n2; ++qv) {
                            int nm = pos.matching_values(pid, v1[pv] + v2[qv], mval, mwh, mli);
                            for (int t = 0; t < nm; ++t) note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), is_pyr);
                            int diff = v1[pv] > v2[qv] ? (v1[pv] - v2[qv]) : (v2[qv] - v1[pv]);
                            if (diff > 0) {
                                nm = pos.matching_values(pid, diff, mval, mwh, mli);
                                for (int t = 0; t < nm; ++t) note_hit(mval[t], mwh[t] ? 1 : (PYR_POPCNT[pos.piece_mask[pid]] == 1 ? 1 : 0), is_pyr);
                            }
                        }
                    }
                }
            }
        }

        if (piece_max > max_gain) {
            sec_gain = max_gain;
            out_sec = out_max;
            max_gain = piece_max;
            out_max = best_tf;
        } else if (piece_max > sec_gain) {
            sec_gain = piece_max;
            out_sec = best_tf;
        }
    }
}

static float reconstruct_eval(const TexelSample& s, const std::vector<TriadEntry>& triads, size_t t_start, size_t t_end, const EvalParams& p) {
    float v = s.const_bias;
    for (int i = 1; i <= 7; ++i) v += s.lin[i - 1] * p.body_score[i];
    v += s.lin[7] * p.goods_lin_x100;
    v += s.lin[8] * p.goods_quad_num;
    int vers[5] = {p.vers_le12, p.vers_le25, p.vers_le49, p.vers_le81, p.vers_gt81};
    for (int k = 0; k < 5; ++k) {
        v += s.lin[9 + k] * (vers[k] * p.eh_vers_mult);
        v += s.lin[14 + k] * (vers[k] * p.home_adv_vers_num);
    }
    v += s.lin[19] * p.circle_val;
    v += s.lin[20] * p.triangle_val;
    v += s.lin[21] * p.square_val;
    v += s.lin[22] * p.ws153_val;
    v += s.lin[23] * p.pyr_base;
    v += s.lin[24] * p.pyr_layer_scale;
    v += s.lin[25] * p.pyr_shape_bonus;
    v += s.lin[26] * p.pyr_black_fortress;
    v += s.lin[27] * p.eh_base;
    v += s.lin[28] * p.eh_adv_mult;
    v += s.lin[29] * p.siege_penalty;
    v += s.lin[30] * p.lib1_penalty;
    v += s.lin[31] * p.edge_adj_penalty;
    v += s.lin[32] * p.big_corner_penalty;
    v += s.lin[33] * p.big_edge_penalty;
    v += s.lin[34] * p.center_inner;
    v += s.lin[35] * p.center_mid;
    v += s.lin[36] * p.mob_weight;
    v += s.lin[37] * p.tempo;

    for (size_t i = t_start; i < t_end; ++i) {
        const auto& te = triads[i];
        float b = te.counts[0] * p.triad_ap_ext + te.counts[1] * p.triad_ap_mid
                + te.counts[2] * p.triad_gp_ext + te.counts[3] * p.triad_gp_mid
                + te.counts[4] * p.triad_hp_ext + te.counts[5] * p.triad_hp_mid;
        if (b > p.triad_pair_cap) b = static_cast<float>(p.triad_pair_cap);
        v += te.sign * b;
    }

    auto tg = [&](const ThreatFeat& tf) -> float {
        if (!tf.active) return 0.0f;
        float g = static_cast<float>((body_score(tf.b_to, p) - body_score(tf.b_from, p))
                + (goods_score(tf.g_to, p) - goods_score(tf.g_from, p))
                + (tf.pyr_hit ? p.pyr_hit_bonus : 0));
        return g > 25000.0f ? 25000.0f : g;
    };
    // Defender = stm (attacker = opp != stm -> eval.cpp else branch: hang_def_*_pct)
    float stm_pen = (tg(s.thr[0]) * p.hang_def_max_pct + tg(s.thr[1]) * p.hang_def_sec_pct) * 0.01f;
    // Defender = opp (attacker = stm == side_to_move -> eval.cpp if branch: hang_att_*_pct)
    float opp_pen = (tg(s.thr[2]) * p.hang_att_max_pct + tg(s.thr[3]) * p.hang_att_sec_pct) * 0.01f;
    v -= stm_pen;
    v += opp_pen;
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: texel_extract <in.rbin> <out.tbin> [max_records]\n";
        return 1;
    }
    init_bitboards();
    init_tables();

    std::string in_path = argv[1];
    std::string out_path = argv[2];
    uint64_t max_rec = (argc >= 4) ? std::stoull(argv[3]) : 0;

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
    RbinHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "RTHN", 4) != 0 || hdr.version != 1 || hdr.record_size != 72) {
        std::cerr << "Invalid .rbin header\n";
        return 1;
    }
    bool score_stm_pov = (hdr.flags & 1u) != 0;
    uint64_t total = max_rec > 0 ? std::min(max_rec, hdr.num_records) : hdr.num_records;

    std::vector<TexelSample> samples;
    std::vector<TriadEntry> triads;
    samples.reserve(static_cast<size_t>(total));

    Position pos;
    StateInfo root;
    uint64_t skipped = 0;
    int checked = 0;
    double max_err = 0.0;
    double sum_err = 0.0;

    for (uint64_t idx = 0; idx < total; ++idx) {
        RbinRecord r{};
        if (!ifs.read(reinterpret_cast<char*>(&r), sizeof(r))) break;
        // Skip random openings, mate scores, or extreme wins for clean Texel tuning
        if ((r.pos_flags & (1u << 3)) || (r.pos_flags & (1u << 6)) || std::abs(r.score_cp) > 12000) {
            ++skipped;
            continue;
        }
        pos.set_empty(root, r.stm);
        for (int pid = 0; pid < NUM_PIECES; ++pid) {
            if (r.sq[pid] < NUM_SQUARES) {
                uint8_t pm = (pid == 13) ? r.w_pyr_mask : (pid == 43 ? r.b_pyr_mask : 0);
                pos.place_piece(r.sq[pid], pid, pm);
            }
        }
        pos.finalize_setup(root, r.stm,
                           r.cap_bodies[0], r.cap_value[0], r.cap_digits[0],
                           r.cap_bodies[1], r.cap_value[1], r.cap_digits[1],
                           r.quiet_clock);
        if (pos.st->outcome.status != STATUS_ONGOING) {
            ++skipped;
            continue;
        }

        TexelSample s{};
        s.game_id = r.game_id;
        s.score_stm_cp = score_stm_pov ? r.score_cp : (r.stm == 0 ? r.score_cp : static_cast<int16_t>(-r.score_cp));
        s.wdl_stm_x2 = (r.stm == 0) ? r.outcome : static_cast<uint8_t>(2 - r.outcome);
        s.lin[37] = 1.0f; // tempo

        size_t t_start = triads.size();
        for (int c = 0; c < 2; ++c) {
            float sign = (c == pos.side_to_move) ? 1.0f : -1.0f;
            int cb = pos.st->cap_bodies[c];
            if (cb >= 8) s.const_bias += sign * 25000.0f;
            else if (cb >= 1) s.lin[cb - 1] += sign;

            int cv = pos.st->cap_value[c];
            if (cv >= 500) s.const_bias += sign * 25000.0f;
            else if (cv > 0) {
                s.lin[7] += sign * (static_cast<float>(cv) / 100.0f);
                s.lin[8] += sign * (static_cast<float>(cv * cv) / 14000.0f);
            }

            uint8_t alive_val[362] = {};
            Bitboard mine = pos.occ_color[c];
            while (mine) {
                int sq = mine.pop_lsb();
                int pid = pos.board[sq];
                const auto& ps = PIECE_SPECS[pid];
                int val = pos.piece_value(pid);
                if (val >= 1 && val <= 361) alive_val[val] = 1;

                if (ps.shape == SHAPE_PYRAMID) {
                    int layers = PYR_POPCNT[pos.piece_mask[pid]];
                    if (layers > 0) {
                        uint8_t sm = PYR_SHAPE_MASK[c][pos.piece_mask[pid]];
                        int shapes = popcnt64(static_cast<uint64_t>(sm));
                        int full_l = PYR_LAYER_COUNT[c];
                        s.lin[23] += sign;
                        s.lin[24] += sign * (static_cast<float>(layers) / static_cast<float>(full_l));
                        s.lin[25] += sign * static_cast<float>(shapes);
                        if (c == BLACK && layers == full_l) s.lin[26] += sign;
                    }
                } else if (ps.shape == SHAPE_SQUARE) {
                    if (ps.value == 153) s.lin[22] += sign;
                    else s.lin[21] += sign;
                } else if (ps.shape == SHAPE_TRIANGLE) {
                    s.lin[20] += sign;
                } else {
                    s.lin[19] += sign;
                }

                int f = sq_file(sq);
                if (f >= 2 && f <= 5) s.lin[34] += sign;
                else if (f == 1 || f == 6) s.lin[35] += sign;

                uint8_t sm = pos.shape_mask_of(pid);
                int mob = 0;
                if (sm & 1) mob += (DIAG1_MASK[sq] & ~pos.occ_all).popcount();
                if (sm & 2) mob += (FLY_TRI_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
                if (sm & 4) mob += (FLY_SQ_MASK[sq] & ~pos.occ_all).popcount() / 2 + 1;
                s.lin[36] += sign * static_cast<float>(mob);

                int rk = sq_rank(sq);
                int adv = (c == WHITE) ? rk : (15 - rk);
                int vb = vers_bucket(val);
                if (is_enemy_half(c, sq)) {
                    s.lin[27] += sign;
                    s.lin[9 + vb] += sign;
                    s.lin[28] += sign * static_cast<float>(adv - 8);
                } else {
                    s.lin[14 + vb] += sign * (static_cast<float>(adv) / 1200.0f);
                }
            }

            if (pos.enemy_half_count[c] >= 2) {
                int half = (c == WHITE) ? 1 : 0;
                Bitboard eh_occ = pos.occ_color[c] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);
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
                            uint8_t tc[6];
                            extract_triad_counts(a, b, alive_val, tc);
                            if (tc[0] | tc[1] | tc[2] | tc[3] | tc[4] | tc[5]) {
                                TriadEntry te{};
                                te.sample_idx = static_cast<uint32_t>(samples.size());
                                te.sign = (c == pos.side_to_move) ? 1 : -1;
                                std::memcpy(te.counts, tc, 6);
                                triads.push_back(te);
                            }
                        }
                    }
                }
            }

            if (c == pos.side_to_move) extract_hanging_side(pos, c, sign, s.lin, s.thr[0], s.thr[1]);
            else extract_hanging_side(pos, c, sign, s.lin, s.thr[2], s.thr[3]);
        }

        if (checked < 1000) {
            int orig = evaluate(pos, EVAL_CLASSICAL_ORIG, ORIG_EVAL_PARAMS);
            if (std::abs(orig) < WIN_BOUND - 20) {
                float rec = reconstruct_eval(s, triads, t_start, triads.size(), ORIG_EVAL_PARAMS);
                double err = std::abs(rec - static_cast<float>(orig));
                if (err > 10.0 && max_err < 10000.0) {
                    std::cerr << "MISMATCH idx=" << idx << " orig=" << orig << " rec=" << rec
                              << " cb=" << s.const_bias << " diff=" << (rec - orig)
                              << " ntri=" << (triads.size() - t_start) << "\n";
                }
                sum_err += err;
                if (err > max_err) max_err = err;
                ++checked;
            }
        }
        samples.push_back(s);
    }

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
    TexelSampleHeader th{};
    std::memcpy(th.magic, "TXEL", 4);
    th.version = 1;
    th.num_samples = static_cast<uint32_t>(samples.size());
    th.num_triads = static_cast<uint32_t>(triads.size());
    th.num_lin_feats = NUM_LIN_FEATS;
    ofs.write(reinterpret_cast<const char*>(&th), sizeof(th));
    ofs.write(reinterpret_cast<const char*>(samples.data()), static_cast<std::streamsize>(samples.size() * sizeof(TexelSample)));
    ofs.write(reinterpret_cast<const char*>(triads.data()), static_cast<std::streamsize>(triads.size() * sizeof(TriadEntry)));

    std::cout << "Extracted " << samples.size() << " samples (" << skipped << " skipped), "
              << triads.size() << " triad entries -> " << out_path
              << " | verify(" << checked << "): mean_err=" << (checked ? sum_err / checked : 0.0)
              << "cp max_err=" << max_err << "cp\n";
    return (max_err < 10.0) ? 0 : 2;
}
