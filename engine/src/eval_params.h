#pragma once

#include <cctype>
#include <fstream>
#include <sstream>
#include <string>

namespace rith {

// Centralized classical evaluation weights.
// ORIG_EVAL_PARAMS reproduces the untouched Phase 3 classical evaluation bit-for-bit.
// DEFAULT_EVAL_PARAMS starts identical to ORIG_EVAL_PARAMS and can be updated from Texel tuning.
struct EvalParams {
    // Common Victory: convex bodies curve (indices 0..8; [0] and [8]=25000 are canonical anchors)
    int body_score[9] = {0, 140, 300, 490, 720, 1000, 1380, 1950, 25000};

    // Common Victory: goods curve: (g * goods_lin_x100) / 100 + (g * g * goods_quad_num) / 14000
    // With (300, 100): exact integer identity to Phase 3 `(g * 3) + (g * g) / 140` for all g >= 0.
    int goods_lin_x100 = 300;
    int goods_quad_num = 100;

    // Progression versatility by piece face value
    int vers_le12 = 26;
    int vers_le25 = 19;
    int vers_le49 = 14;
    int vers_le81 = 10;
    int vers_gt81 = 4;

    // Piece utility values
    int circle_val = 60;
    int triangle_val = 90;
    int square_val = 105;
    int ws153_val = 150;
    int pyr_base = 145;
    int pyr_layer_scale = 110;
    int pyr_shape_bonus = 48;
    int pyr_black_fortress = 45;

    // Progression race terms
    int eh_base = 46;
    int eh_vers_mult = 3;
    int eh_adv_mult = 4;
    int home_adv_vers_num = 100; // (adv * vers * home_adv_vers_num) / 1200 == (adv * vers) / 12
    int triad_ap_ext = 240;
    int triad_ap_mid = 260;
    int triad_gp_ext = 220;
    int triad_gp_mid = 230;
    int triad_hp_ext = 200;
    int triad_hp_mid = 210;
    int triad_pair_cap = 360;

    // Hanging & Siege terms
    int siege_penalty = 220;
    int lib1_penalty = 40;
    int edge_adj_penalty = 10;
    int big_corner_penalty = 36;
    int big_edge_penalty = 14;
    int pyr_hit_bonus = 40;
    int hang_att_max_pct = 90; // 9/10
    int hang_att_sec_pct = 25; // 1/4
    int hang_def_max_pct = 25; // 1/4
    int hang_def_sec_pct = 50; // 1/2

    // Center, mobility, tempo
    int center_inner = 8; // files c..f
    int center_mid = 4;   // files b, g
    int mob_weight = 3;
    int tempo = 18;
};

// Exact untouched Phase 3 snapshot (do not modify!).
inline constexpr EvalParams ORIG_EVAL_PARAMS{};

// Active classical parameters: verified Texel-tuned weights (nnue/texel_params.txt).
// Verified vs ORIG_EVAL_PARAMS: +401.9 ± 84.6 Elo (182-0-18, seed=1563) and +511.5 ± 179.6 Elo (114-0-6, seed=4242).
inline constexpr EvalParams TEXEL_EVAL_PARAMS_V1 = {
    /* body_score[9]      */ {0, 29, 60, 120, 200, 300, 495, 661, 25000},
    /* goods_lin_x100     */ 20,
    /* goods_quad_num     */ 63,
    /* vers_le12          */ 27,
    /* vers_le25          */ 80,
    /* vers_le49          */ 62,
    /* vers_le81          */ 76,
    /* vers_gt81          */ 60,
    /* circle_val         */ 10,
    /* triangle_val       */ 44,
    /* square_val         */ 104,
    /* ws153_val          */ 360,
    /* pyr_base           */ 199,
    /* pyr_layer_scale    */ 49,
    /* pyr_shape_bonus    */ 7,
    /* pyr_black_fortress */ 61,
    /* eh_base            */ 145,
    /* eh_vers_mult       */ 0,
    /* eh_adv_mult        */ -5,
    /* home_adv_vers_num  */ 500,
    /* triad_ap_ext       */ 277,
    /* triad_ap_mid       */ 330,
    /* triad_gp_ext       */ 222,
    /* triad_gp_mid       */ 465,
    /* triad_hp_ext       */ 270,
    /* triad_hp_mid       */ 279,
    /* triad_pair_cap     */ 735,
    /* siege_penalty      */ 377,
    /* lib1_penalty       */ 39,
    /* edge_adj_penalty   */ 10,
    /* big_corner_penalty */ 27,
    /* big_edge_penalty   */ 6,
    /* pyr_hit_bonus      */ 14,
    /* hang_att_max_pct   */ 69,
    /* hang_att_sec_pct   */ 33,
    /* hang_def_max_pct   */ 0,
    /* hang_def_sec_pct   */ 6,
    /* center_inner       */ 11,
    /* center_mid         */ -3,
    /* mob_weight         */ 5,
    /* tempo              */ 23
};

inline EvalParams DEFAULT_EVAL_PARAMS = TEXEL_EVAL_PARAMS_V1;

inline std::string dump_eval_params(const EvalParams& p) {
    std::ostringstream oss;
    for (int i = 1; i <= 7; ++i) oss << "body_score_" << i << " = " << p.body_score[i] << "\n";
    oss << "goods_lin_x100 = " << p.goods_lin_x100 << "\n";
    oss << "goods_quad_num = " << p.goods_quad_num << "\n";
    oss << "vers_le12 = " << p.vers_le12 << "\n";
    oss << "vers_le25 = " << p.vers_le25 << "\n";
    oss << "vers_le49 = " << p.vers_le49 << "\n";
    oss << "vers_le81 = " << p.vers_le81 << "\n";
    oss << "vers_gt81 = " << p.vers_gt81 << "\n";
    oss << "circle_val = " << p.circle_val << "\n";
    oss << "triangle_val = " << p.triangle_val << "\n";
    oss << "square_val = " << p.square_val << "\n";
    oss << "ws153_val = " << p.ws153_val << "\n";
    oss << "pyr_base = " << p.pyr_base << "\n";
    oss << "pyr_layer_scale = " << p.pyr_layer_scale << "\n";
    oss << "pyr_shape_bonus = " << p.pyr_shape_bonus << "\n";
    oss << "pyr_black_fortress = " << p.pyr_black_fortress << "\n";
    oss << "eh_base = " << p.eh_base << "\n";
    oss << "eh_vers_mult = " << p.eh_vers_mult << "\n";
    oss << "eh_adv_mult = " << p.eh_adv_mult << "\n";
    oss << "home_adv_vers_num = " << p.home_adv_vers_num << "\n";
    oss << "triad_ap_ext = " << p.triad_ap_ext << "\n";
    oss << "triad_ap_mid = " << p.triad_ap_mid << "\n";
    oss << "triad_gp_ext = " << p.triad_gp_ext << "\n";
    oss << "triad_gp_mid = " << p.triad_gp_mid << "\n";
    oss << "triad_hp_ext = " << p.triad_hp_ext << "\n";
    oss << "triad_hp_mid = " << p.triad_hp_mid << "\n";
    oss << "triad_pair_cap = " << p.triad_pair_cap << "\n";
    oss << "siege_penalty = " << p.siege_penalty << "\n";
    oss << "lib1_penalty = " << p.lib1_penalty << "\n";
    oss << "edge_adj_penalty = " << p.edge_adj_penalty << "\n";
    oss << "big_corner_penalty = " << p.big_corner_penalty << "\n";
    oss << "big_edge_penalty = " << p.big_edge_penalty << "\n";
    oss << "pyr_hit_bonus = " << p.pyr_hit_bonus << "\n";
    oss << "hang_att_max_pct = " << p.hang_att_max_pct << "\n";
    oss << "hang_att_sec_pct = " << p.hang_att_sec_pct << "\n";
    oss << "hang_def_max_pct = " << p.hang_def_max_pct << "\n";
    oss << "hang_def_sec_pct = " << p.hang_def_sec_pct << "\n";
    oss << "center_inner = " << p.center_inner << "\n";
    oss << "center_mid = " << p.center_mid << "\n";
    oss << "mob_weight = " << p.mob_weight << "\n";
    oss << "tempo = " << p.tempo << "\n";
    return oss.str();
}

inline bool set_eval_param_kv(EvalParams& p, const std::string& key, int v) noexcept {
    if (key == "body_score_1") { p.body_score[1] = v; return true; }
    if (key == "body_score_2") { p.body_score[2] = v; return true; }
    if (key == "body_score_3") { p.body_score[3] = v; return true; }
    if (key == "body_score_4") { p.body_score[4] = v; return true; }
    if (key == "body_score_5") { p.body_score[5] = v; return true; }
    if (key == "body_score_6") { p.body_score[6] = v; return true; }
    if (key == "body_score_7") { p.body_score[7] = v; return true; }
    if (key == "goods_lin_x100") { p.goods_lin_x100 = v; return true; }
    if (key == "goods_quad_num") { p.goods_quad_num = v; return true; }
    if (key == "vers_le12") { p.vers_le12 = v; return true; }
    if (key == "vers_le25") { p.vers_le25 = v; return true; }
    if (key == "vers_le49") { p.vers_le49 = v; return true; }
    if (key == "vers_le81") { p.vers_le81 = v; return true; }
    if (key == "vers_gt81") { p.vers_gt81 = v; return true; }
    if (key == "circle_val") { p.circle_val = v; return true; }
    if (key == "triangle_val") { p.triangle_val = v; return true; }
    if (key == "square_val") { p.square_val = v; return true; }
    if (key == "ws153_val") { p.ws153_val = v; return true; }
    if (key == "pyr_base") { p.pyr_base = v; return true; }
    if (key == "pyr_layer_scale") { p.pyr_layer_scale = v; return true; }
    if (key == "pyr_shape_bonus") { p.pyr_shape_bonus = v; return true; }
    if (key == "pyr_black_fortress") { p.pyr_black_fortress = v; return true; }
    if (key == "eh_base") { p.eh_base = v; return true; }
    if (key == "eh_vers_mult") { p.eh_vers_mult = v; return true; }
    if (key == "eh_adv_mult") { p.eh_adv_mult = v; return true; }
    if (key == "home_adv_vers_num") { p.home_adv_vers_num = v; return true; }
    if (key == "triad_ap_ext") { p.triad_ap_ext = v; return true; }
    if (key == "triad_ap_mid") { p.triad_ap_mid = v; return true; }
    if (key == "triad_gp_ext") { p.triad_gp_ext = v; return true; }
    if (key == "triad_gp_mid") { p.triad_gp_mid = v; return true; }
    if (key == "triad_hp_ext") { p.triad_hp_ext = v; return true; }
    if (key == "triad_hp_mid") { p.triad_hp_mid = v; return true; }
    if (key == "triad_pair_cap") { p.triad_pair_cap = v; return true; }
    if (key == "siege_penalty") { p.siege_penalty = v; return true; }
    if (key == "lib1_penalty") { p.lib1_penalty = v; return true; }
    if (key == "edge_adj_penalty") { p.edge_adj_penalty = v; return true; }
    if (key == "big_corner_penalty") { p.big_corner_penalty = v; return true; }
    if (key == "big_edge_penalty") { p.big_edge_penalty = v; return true; }
    if (key == "pyr_hit_bonus") { p.pyr_hit_bonus = v; return true; }
    if (key == "hang_att_max_pct") { p.hang_att_max_pct = v; return true; }
    if (key == "hang_att_sec_pct") { p.hang_att_sec_pct = v; return true; }
    if (key == "hang_def_max_pct") { p.hang_def_max_pct = v; return true; }
    if (key == "hang_def_sec_pct") { p.hang_def_sec_pct = v; return true; }
    if (key == "center_inner") { p.center_inner = v; return true; }
    if (key == "center_mid") { p.center_mid = v; return true; }
    if (key == "mob_weight") { p.mob_weight = v; return true; }
    if (key == "tempo") { p.tempo = v; return true; }
    return false;
}

inline bool load_eval_params_file(const std::string& path, EvalParams& out, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot_open_eval_params " + path;
        return false;
    }
    EvalParams tmp = ORIG_EVAL_PARAMS;
    std::string line;
    int lineno = 0;
    int count = 0;
    while (std::getline(ifs, line)) {
        ++lineno;
        size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        auto trim = [](std::string& s) {
            size_t a = 0;
            while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
            size_t b = s.size();
            while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
            s = s.substr(a, b - a);
        };
        trim(line);
        if (line.empty()) continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) {
            err = "eval_params_syntax_line_" + std::to_string(lineno);
            return false;
        }
        std::string key = line.substr(0, eq);
        std::string vs = line.substr(eq + 1);
        trim(key);
        trim(vs);
        int val = 0;
        try {
            size_t idx = 0;
            long long ll = std::stoll(vs, &idx, 10);
            if (idx != vs.size() || ll < -100000 || ll > 100000) {
                err = "eval_params_bad_value_line_" + std::to_string(lineno);
                return false;
            }
            val = static_cast<int>(ll);
        } catch (...) {
            err = "eval_params_bad_value_line_" + std::to_string(lineno);
            return false;
        }
        if (!set_eval_param_kv(tmp, key, val)) {
            err = "eval_params_unknown_key_" + key;
            return false;
        }
        ++count;
    }
    if (count == 0) {
        err = "eval_params_empty_file";
        return false;
    }
    tmp.body_score[0] = 0;
    tmp.body_score[8] = 25000;
    out = tmp;
    return true;
}

} // namespace rith
