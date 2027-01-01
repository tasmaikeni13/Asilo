#include "nnue.h"
#include "tables.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

#if defined(__AVX2__) && !defined(NO_AVX2)
#include <immintrin.h>
#define RITH_NNUE_USE_AVX2 1
#else
#define RITH_NNUE_USE_AVX2 0
#endif

namespace rith::nnue {

// Cap-value thermometer thresholds (must match nnue/features.py byte-for-byte!)
static constexpr int CAP_VAL_THRESHOLDS[24] = {
    20, 40, 60, 80, 100, 120, 139, 160,
    185, 211, 240, 275, 300, 325, 347, 365,
    385, 405, 425, 445, 460, 475, 488, 495
};

static constexpr int QUIET_THRESHOLDS[8] = {
    30, 50, 65, 75, 82, 88, 93, 97
};

static constexpr int PYR_GLOBAL_OFFSET[2] = {0, WHITE_PYR_LAYERS}; // 0..5 = W, 6..10 = B
static constexpr int TOTAL_PYR_LAYERS = WHITE_PYR_LAYERS + BLACK_PYR_LAYERS; // 11

static inline int value_bucket(int val) noexcept {
    if (val <= 12) return 0;
    if (val <= 25) return 1;
    if (val <= 49) return 2;
    if (val <= 81) return 3;
    if (val <= 153) return 4;
    return 5;
}

static inline int rel_sq(int sq, int persp) noexcept {
    return (persp == WHITE) ? sq : (sq ^ 127); // Exact 180-degree rotation
}

static inline int rel_rank(int sq, int persp) noexcept {
    return rel_sq(sq, persp) >> 3;
}

static inline uint8_t* align_up_32(uint8_t* p) noexcept {
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    uintptr_t aligned = (addr + 31u) & ~static_cast<uintptr_t>(31u);
    return reinterpret_cast<uint8_t*>(aligned);
}

static inline uint32_t compute_layout(const Header& hdr, Network::Layout& lay) noexcept {
    lay = Network::Layout{};
    int cur = 0;

    lay.base_piece_sq = cur;
    if (hdr.persp_mode == PERSP_SINGLE) {
        cur += NUM_PIECES * NUM_SQUARES; // 6,144
    } else {
        cur += 2 * NUM_PIECES * NUM_SQUARES; // 12,288
    }

    if (hdr.persp_mode == PERSP_DUAL_ASYM_SHARED) {
        lay.shape_sq_off = cur;
        cur += 2 * 4 * NUM_SQUARES; // 1,024: (is_enemy, shape 0..3, rel_sq)
        lay.val_rank_off = cur;
        cur += 2 * 6 * RANKS; // 192: (is_enemy, val_bucket 0..5, rel_rank)
    }

    if (hdr.pyr_mode >= 1) {
        lay.pyr_bits_off = cur;
        if (hdr.persp_mode == PERSP_SINGLE) cur += TOTAL_PYR_LAYERS; // 11
        else cur += 2 * TOTAL_PYR_LAYERS; // 22
    }
    if (hdr.pyr_mode >= 2) {
        lay.pyr_sq_off = cur;
        if (hdr.persp_mode == PERSP_SINGLE) cur += TOTAL_PYR_LAYERS * NUM_SQUARES; // 1,408
        else cur += 2 * TOTAL_PYR_LAYERS * NUM_SQUARES; // 2,816
    }

    if (hdr.cnt_mode >= 1) {
        lay.cap_bodies_off = cur;
        cur += 2 * 7; // 14 (0..7 -> thresholds 1..7)
        lay.cap_value_off = cur;
        cur += 2 * 24; // 48
    }
    if (hdr.cnt_mode >= 2) {
        lay.enemy_half_off = cur;
        cur += 2 * 6; // 12 (thresholds 1..6)
    }
    if (hdr.quiet_mode >= 1) {
        lay.quiet_off = cur;
        cur += 8;
    }
    if (hdr.hl_mode >= 1) {
        lay.hl_off = cur;
        cur += 2 * 2 * 38; // 152: (color/enemy, >=2 or >=3, half_line 0..37)
    }
    if (hdr.triad_mode >= 1) {
        lay.triad_off = cur;
        cur += 2 * 2 * 38 + 2 * 3 * 3 + 2 * 3; // 152 + 18 + 6 = 176
    }
    if (hdr.siege_mode >= 1) {
        lay.siege_off = cur;
        cur += 2 * 6; // 12
    }

    lay.total = cur;
    return static_cast<uint32_t>(cur);
}

namespace {

struct TriadState {
    uint64_t live_lines = 0; // bits 0..37
    uint64_t eh_lines = 0;   // bits 0..37
    uint16_t glob = 0;       // bits 0..8: prog*3 + {0:>=1 live line, 1:>=2 live lines, 2:eh}; bits 9..11: 3-of-3 off-line
};

static inline int exact_isqrt(int prod) noexcept {
    int r = static_cast<int>(std::sqrt(static_cast<double>(prod)) + 0.5);
    return (r * r == prod) ? r : 0;
}

static inline void check_pair_completions(int a, int b,
                                          const uint8_t alive_val[362],
                                          const uint8_t eh_val[362],
                                          uint8_t out_live[3],
                                          uint8_t out_eh[3]) noexcept {
    auto hit = [&](int prog, int t) noexcept {
        if (t >= 1 && t <= 361 && t != a && t != b) {
            if (alive_val[t]) out_live[prog] = 1;
            if (eh_val[t]) out_eh[prog] = 1;
        }
    };
    int d = b - a;
    hit(0, b + d);
    hit(0, a - d);
    if (((a + b) & 1) == 0) hit(0, (a + b) >> 1);

    int bb = b * b;
    if (bb % a == 0) hit(1, bb / a);
    int aa = a * a;
    if (aa % b == 0) hit(1, aa / b);
    int r = exact_isqrt(a * b);
    if (r > a && r < b) hit(1, r);

    int ab = a * b;
    int den1 = 2 * a - b;
    if (den1 > 0 && ab % den1 == 0) hit(2, ab / den1);
    int den2 = 2 * b - a;
    if (den2 > 0 && ab % den2 == 0) hit(2, ab / den2);
    int two_ab = 2 * ab;
    if (two_ab % (a + b) == 0) hit(2, two_ab / (a + b));
}

static inline TriadState compute_triad_state(const Position& pos, int c) noexcept {
    TriadState ts{};
    if (pos.enemy_half_count[c] < 2) return ts;

    uint8_t alive_val[362] = {};
    uint8_t eh_val[362] = {};
    Bitboard mine = pos.occ_color[c];
    while (mine) {
        int val = pos.piece_value(pos.board[mine.pop_lsb()]);
        if (val >= 1 && val <= 361) alive_val[val] = 1;
    }

    int half = (c == WHITE) ? 1 : 0;
    Bitboard eh_occ = pos.occ_color[c] & (half ? BB_BLACK_HALF : BB_WHITE_HALF);
    uint64_t touched = 0;
    Bitboard tmp = eh_occ;
    int distinct_eh[24];
    int nd = 0;
    while (tmp) {
        int sq = tmp.pop_lsb();
        int val = pos.piece_value(pos.board[sq]);
        if (val >= 1 && val <= 361 && !eh_val[val]) {
            eh_val[val] = 1;
            distinct_eh[nd++] = val;
        }
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) touched |= (1ULL << li);
        }
    }

    uint64_t prog_live_lines[3] = {0, 0, 0};
    uint8_t prog_eh_any[3] = {0, 0, 0};
    while (touched) {
        int li = lsb64(touched);
        touched &= touched - 1;
        Bitboard on_line = eh_occ & HALF_LINES[half][li].mask;
        if (on_line.popcount() < 2) continue;
        int vals[8], n = 0;
        while (on_line) vals[n++] = pos.piece_value(pos.board[on_line.pop_lsb()]);
        uint8_t llive[3] = {0, 0, 0};
        uint8_t leh[3] = {0, 0, 0};
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int a = vals[i], b = vals[j];
                if (a <= 0 || b <= 0 || a == b) continue;
                if (a > b) std::swap(a, b);
                check_pair_completions(a, b, alive_val, eh_val, llive, leh);
            }
        }
        bool any_l = false, any_e = false;
        for (int p = 0; p < 3; ++p) {
            if (llive[p]) { any_l = true; prog_live_lines[p] |= (1ULL << li); }
            if (leh[p])   { any_e = true; prog_eh_any[p] = 1; }
        }
        if (any_l) ts.live_lines |= (1ULL << li);
        if (any_e) ts.eh_lines   |= (1ULL << li);
    }

    for (int p = 0; p < 3; ++p) {
        int lc = popcnt64(prog_live_lines[p]);
        if (lc >= 1) ts.glob |= static_cast<uint16_t>(1u << (p * 3 + 0));
        if (lc >= 2) ts.glob |= static_cast<uint16_t>(1u << (p * 3 + 1));
        if (prog_eh_any[p]) ts.glob |= static_cast<uint16_t>(1u << (p * 3 + 2));
    }

    if (nd >= 3) {
        static const uint8_t zero_val[362] = {};
        uint8_t dummy_l[3] = {0, 0, 0};
        uint8_t off_eh[3] = {0, 0, 0};
        for (int i = 0; i < nd; ++i) {
            for (int j = i + 1; j < nd; ++j) {
                int a = distinct_eh[i], b = distinct_eh[j];
                if (a > b) std::swap(a, b);
                check_pair_completions(a, b, zero_val, eh_val, dummy_l, off_eh);
            }
        }
        for (int p = 0; p < 3; ++p) {
            if (off_eh[p]) ts.glob |= static_cast<uint16_t>(1u << (9 + p));
        }
    }
    return ts;
}

static inline uint8_t siege_state_of(const Position& pos, int pid, int sq) noexcept {
    int opp = other_color(PIECE_SPECS[pid].color);
    int adj = ORTH1_COUNT[sq];
    int oadj = (ORTH1_MASK[sq] & pos.occ_color[opp]).popcount();
    uint8_t big = (pos.piece_value(pid) >= 64) ? 4u : 0u;
    if (oadj == adj) return static_cast<uint8_t>(2u | big);
    if (oadj == adj - 1) return static_cast<uint8_t>(1u | big);
    return 0u;
}

static inline void siege_tot_adjust(uint8_t tot[4], uint8_t state, int delta) noexcept {
    uint8_t kind = state & 3u;
    if (kind == 2u) {
        tot[0] = static_cast<uint8_t>(static_cast<int>(tot[0]) + delta);
        if (state & 4u) tot[1] = static_cast<uint8_t>(static_cast<int>(tot[1]) + delta);
    } else if (kind == 1u) {
        tot[2] = static_cast<uint8_t>(static_cast<int>(tot[2]) + delta);
        if (state & 4u) tot[3] = static_cast<uint8_t>(static_cast<int>(tot[3]) + delta);
    }
}

static inline uint8_t siege_bits_from_tot(const uint8_t tot[4]) noexcept {
    uint8_t b = 0;
    if (tot[0] >= 1) b |= static_cast<uint8_t>(1u << 0);
    if (tot[0] >= 2) b |= static_cast<uint8_t>(1u << 1);
    if (tot[1] >= 1) b |= static_cast<uint8_t>(1u << 2);
    if (tot[2] >= 1) b |= static_cast<uint8_t>(1u << 3);
    if (tot[2] >= 2) b |= static_cast<uint8_t>(1u << 4);
    if (tot[3] >= 1) b |= static_cast<uint8_t>(1u << 5);
    return b;
}

static inline void init_siege_slot(const Position& pos, AccSlot& slot) noexcept {
    std::memset(slot.piece_siege, 0, sizeof(slot.piece_siege));
    std::memset(slot.siege_tot, 0, sizeof(slot.siege_tot));
    Bitboard occ = pos.occ_all;
    while (occ) {
        int sq = occ.pop_lsb();
        int pid = pos.board[sq];
        uint8_t st = siege_state_of(pos, pid, sq);
        slot.piece_siege[pid] = st;
        if (st) siege_tot_adjust(slot.siege_tot[PIECE_SPECS[pid].color], st, +1);
    }
    slot.siege_bits[0] = siege_bits_from_tot(slot.siege_tot[0]);
    slot.siege_bits[1] = siege_bits_from_tot(slot.siege_tot[1]);
}

static inline void update_siege_incremental(const Position& pos, const AccSlot& prev_slot,
                                            AccSlot& cur_slot, const StateInfo* cur_st) noexcept {
    std::memcpy(cur_slot.piece_siege, prev_slot.piece_siege, sizeof(cur_slot.piece_siege));
    std::memcpy(cur_slot.siege_tot, prev_slot.siege_tot, sizeof(cur_slot.siege_tot));

    uint64_t done_mask = 0;
    auto set_pid_state = [&](int pid, uint8_t ns) noexcept {
        uint64_t bit = 1ULL << pid;
        if (done_mask & bit) return;
        done_mask |= bit;
        uint8_t os = cur_slot.piece_siege[pid];
        if (os == ns) return;
        int c = PIECE_SPECS[pid].color;
        if (os) siege_tot_adjust(cur_slot.siege_tot[c], os, -1);
        if (ns) siege_tot_adjust(cur_slot.siege_tot[c], ns, +1);
        cur_slot.piece_siege[pid] = ns;
    };

    Bitboard touched{};
    if (cur_st->moved_from >= 0 && cur_st->moved_pid >= 0) {
        touched |= ORTH1_MASK[cur_st->moved_from];
        touched |= ORTH1_MASK[cur_st->moved_to];
        set_pid_state(cur_st->moved_pid, siege_state_of(pos, cur_st->moved_pid, cur_st->moved_to));
    }
    for (int i = 0; i < cur_st->num_captures; ++i) {
        const CaptureUndo& u = cur_st->captures[i];
        if (u.new_pyr_mask == 0) {
            touched |= ORTH1_MASK[u.sq];
            set_pid_state(u.pid, 0u);
        } else {
            // Partial pyramid peel: occupancy unchanged, only val >= 64 threshold may flip
            set_pid_state(u.pid, siege_state_of(pos, u.pid, u.sq));
        }
    }
    Bitboard occ_touched = touched & pos.occ_all;
    while (occ_touched) {
        int sq = occ_touched.pop_lsb();
        int pid = pos.board[sq];
        set_pid_state(pid, siege_state_of(pos, pid, sq));
    }
    cur_slot.siege_bits[0] = siege_bits_from_tot(cur_slot.siege_tot[0]);
    cur_slot.siege_bits[1] = siege_bits_from_tot(cur_slot.siege_tot[1]);
}

static inline uint8_t compute_siege_bits(const Position& pos, int c) noexcept {
    int opp = other_color(c);
    Bitboard occ = pos.occ_color[c];
    Bitboard opp_occ = pos.occ_color[opp];
    int n_siege = 0, n_near = 0;
    bool big_siege = false, big_near = false;
    while (occ) {
        int sq = occ.pop_lsb();
        int adj = ORTH1_COUNT[sq];
        int oadj = (ORTH1_MASK[sq] & opp_occ).popcount();
        if (oadj == adj) {
            ++n_siege;
            if (pos.piece_value(pos.board[sq]) >= 64) big_siege = true;
        } else if (oadj == adj - 1) {
            ++n_near;
            if (pos.piece_value(pos.board[sq]) >= 64) big_near = true;
        }
    }
    uint8_t b = 0;
    if (n_siege >= 1) b |= static_cast<uint8_t>(1u << 0);
    if (n_siege >= 2) b |= static_cast<uint8_t>(1u << 1);
    if (big_siege)    b |= static_cast<uint8_t>(1u << 2);
    if (n_near >= 1)  b |= static_cast<uint8_t>(1u << 3);
    if (n_near >= 2)  b |= static_cast<uint8_t>(1u << 4);
    if (big_near)     b |= static_cast<uint8_t>(1u << 5);
    return b;
}

static inline void emit_triad_diff(const Network* net, int triad_off, int enemy,
                                   uint64_t old_live, uint64_t new_live,
                                   uint64_t old_eh, uint64_t new_eh,
                                   uint16_t old_glob, uint16_t new_glob,
                                   int16_t* acc) noexcept {
    uint64_t add_l = new_live & ~old_live;
    uint64_t sub_l = old_live & ~new_live;
    while (add_l) { int li = lsb64(add_l); add_l &= add_l - 1; net->add_feature(triad_off + (enemy * 2 + 0) * 38 + li, acc); }
    while (sub_l) { int li = lsb64(sub_l); sub_l &= sub_l - 1; net->sub_feature(triad_off + (enemy * 2 + 0) * 38 + li, acc); }

    uint64_t add_e = new_eh & ~old_eh;
    uint64_t sub_e = old_eh & ~new_eh;
    while (add_e) { int li = lsb64(add_e); add_e &= add_e - 1; net->add_feature(triad_off + (enemy * 2 + 1) * 38 + li, acc); }
    while (sub_e) { int li = lsb64(sub_e); sub_e &= sub_e - 1; net->sub_feature(triad_off + (enemy * 2 + 1) * 38 + li, acc); }

    uint16_t add_g = static_cast<uint16_t>(new_glob & ~old_glob);
    uint16_t sub_g = static_cast<uint16_t>(old_glob & ~new_glob);
    for (int b = 0; b < 9; ++b) {
        if ((add_g >> b) & 1u) net->add_feature(triad_off + 152 + enemy * 9 + b, acc);
        if ((sub_g >> b) & 1u) net->sub_feature(triad_off + 152 + enemy * 9 + b, acc);
    }
    for (int p = 0; p < 3; ++p) {
        if ((add_g >> (9 + p)) & 1u) net->add_feature(triad_off + 170 + enemy * 3 + p, acc);
        if ((sub_g >> (9 + p)) & 1u) net->sub_feature(triad_off + 170 + enemy * 3 + p, acc);
    }
}

static inline void emit_siege_diff(const Network* net, int siege_off, int enemy,
                                   uint8_t old_b, uint8_t new_b, int16_t* acc) noexcept {
    uint8_t add_b = static_cast<uint8_t>(new_b & ~old_b);
    uint8_t sub_b = static_cast<uint8_t>(old_b & ~new_b);
    for (int k = 0; k < 6; ++k) {
        if ((add_b >> k) & 1u) net->add_feature(siege_off + enemy * 6 + k, acc);
        if ((sub_b >> k) & 1u) net->sub_feature(siege_off + enemy * 6 + k, acc);
    }
}

} // namespace

bool Network::using_avx2() noexcept {
    return RITH_NNUE_USE_AVX2 != 0;
}

void Network::clear() noexcept {
    loaded_ = false;
    path_.clear();
    hdr_ = Header{};
    layout_ = Layout{};
    ft_weights_.clear();
    ft_bias_.clear();
    out_weights_.clear();
    out_bias_.clear();
    aligned_blob_.clear();
    ft_w_aligned_ = nullptr;
    ft_b_aligned_ = nullptr;
    out_w_aligned_ = nullptr;
    ft_w_stride_ = 0;
}

bool Network::load(const std::string& path, std::string& err) {
    clear();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "Cannot open NNUE file: " + path;
        return false;
    }
    std::streamsize fsize = ifs.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(Header))) {
        err = "NNUE file too small for header";
        return false;
    }
    ifs.seekg(0, std::ios::beg);

    Header hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(Header))) {
        err = "Failed reading NNUE header";
        return false;
    }
    if (std::memcmp(hdr.magic, RNNUE_MAGIC, 4) != 0) {
        err = "Invalid NNUE magic (expected RNNU)";
        return false;
    }
    if (hdr.version != RNNUE_VERSION) {
        err = "Unsupported NNUE version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.hidden_size == 0 || hdr.hidden_size > RNNUE_MAX_HIDDEN || (hdr.hidden_size % 16) != 0) {
        err = "Invalid NNUE hidden_size (must be multiple of 16 in [16..512]): " + std::to_string(hdr.hidden_size);
        return false;
    }
    if (hdr.persp_mode > PERSP_DUAL_ASYM_SHARED) {
        err = "Invalid NNUE persp_mode";
        return false;
    }
    uint8_t expected_persp = (hdr.persp_mode == PERSP_SINGLE) ? 1 : 2;
    if (hdr.num_persp != expected_persp) {
        err = "NNUE num_persp mismatches persp_mode";
        return false;
    }
    if (hdr.activation > ACT_PAIRWISE) {
        err = "Invalid NNUE activation mode";
        return false;
    }
    if (hdr.activation == ACT_PAIRWISE && (hdr.hidden_size % 32) != 0) {
        err = "NNUE PairwiseMul requires hidden_size to be a multiple of 32";
        return false;
    }
    if (hdr.bucket_mode > BUCKET_URGENCY8) {
        err = "Invalid NNUE bucket_mode";
        return false;
    }
    if (hdr.pyr_mode > 2 || hdr.cnt_mode > 2 || hdr.quiet_mode > 1 || hdr.hl_mode > 1
        || hdr.triad_mode > 1 || hdr.siege_mode > 1) {
        err = "Invalid NNUE auxiliary feature mode";
        return false;
    }
    if (hdr.num_buckets == 0 || hdr.num_buckets > RNNUE_MAX_BUCKETS) {
        err = "Invalid NNUE num_buckets";
        return false;
    }
    if (hdr.qa <= 0 || hdr.qa > 512 || hdr.qb <= 0 || hdr.qb > 512 || hdr.scale_cp <= 0 || hdr.scale_cp > 4000) {
        err = "Invalid NNUE quantization scales";
        return false;
    }

    int base_buckets = (hdr.bucket_mode == BUCKET_NONE) ? 1
                     : (hdr.bucket_mode == BUCKET_URGENCY4) ? 4 : 8;
    int expected_buckets = (hdr.persp_mode == PERSP_SINGLE && (hdr.flags & 1))
                         ? base_buckets * 2 : base_buckets;
    if (hdr.num_buckets != expected_buckets) {
        err = "NNUE num_buckets mismatches bucket_mode/flags";
        return false;
    }

    Layout lay{};
    uint32_t expected_features = compute_layout(hdr, lay);
    if (hdr.num_features != expected_features) {
        err = "NNUE feature count mismatch: file=" + std::to_string(hdr.num_features)
            + " expected=" + std::to_string(expected_features);
        return false;
    }

    const size_t H = hdr.hidden_size;
    const size_t F = hdr.num_features;
    const size_t out_per_persp = (hdr.activation == ACT_PAIRWISE) ? (H / 2) : H;
    const size_t in_out = static_cast<size_t>(hdr.num_persp) * out_per_persp;
    const size_t B = hdr.num_buckets;

    const uint64_t bytes_ft_w = static_cast<uint64_t>(F) * H * sizeof(int16_t);
    const uint64_t bytes_ft_b = static_cast<uint64_t>(H) * sizeof(int16_t);
    const uint64_t bytes_out_w = static_cast<uint64_t>(B) * in_out * sizeof(int16_t);
    const uint64_t bytes_out_b = static_cast<uint64_t>(B) * sizeof(int32_t);
    const uint64_t expected_size = sizeof(Header) + bytes_ft_w + bytes_ft_b + bytes_out_w + bytes_out_b;

    if (static_cast<uint64_t>(fsize) != expected_size) {
        err = "NNUE file size mismatch: got=" + std::to_string(fsize)
            + " expected=" + std::to_string(expected_size);
        return false;
    }

    // Allocate single 32-byte aligned blob for FT weights, FT bias, and output weights
    ft_w_stride_ = H;
    const size_t pad = 64;
    size_t blob_bytes = static_cast<size_t>(bytes_ft_w + bytes_ft_b + bytes_out_w) + pad * 4;
    aligned_blob_.assign(blob_bytes, 0);
    uint8_t* ptr = align_up_32(aligned_blob_.data());
    int16_t* dst_ft_w = reinterpret_cast<int16_t*>(ptr);
    ptr = align_up_32(ptr + bytes_ft_w);
    int16_t* dst_ft_b = reinterpret_cast<int16_t*>(ptr);
    ptr = align_up_32(ptr + bytes_ft_b);
    int16_t* dst_out_w = reinterpret_cast<int16_t*>(ptr);

    out_bias_.assign(B, 0);

    if (!ifs.read(reinterpret_cast<char*>(dst_ft_w), static_cast<std::streamsize>(bytes_ft_w)) ||
        !ifs.read(reinterpret_cast<char*>(dst_ft_b), static_cast<std::streamsize>(bytes_ft_b)) ||
        !ifs.read(reinterpret_cast<char*>(dst_out_w), static_cast<std::streamsize>(bytes_out_w)) ||
        !ifs.read(reinterpret_cast<char*>(out_bias_.data()), static_cast<std::streamsize>(bytes_out_b))) {
        clear();
        err = "Truncated read while loading NNUE weights";
        return false;
    }

    // Validate weight ranges to prevent int16/int32 overflow during inference
    const size_t n_out_w = static_cast<size_t>(B) * in_out;
    for (size_t i = 0; i < n_out_w; ++i) {
        if (dst_out_w[i] < -128 || dst_out_w[i] > 127) {
            // Enforce safe [-127, 127] when SCReLU or PairwiseMul uses int16 mullo(a, w)
            if ((hdr.activation == ACT_SCRELU || hdr.activation == ACT_PAIRWISE)
                && std::abs(static_cast<int>(dst_out_w[i])) * hdr.qa > 32767) {
                clear();
                err = "NNUE output weight out of safe int16 range";
                return false;
            }
        }
    }

    hdr_ = hdr;
    layout_ = lay;
    ft_w_aligned_ = dst_ft_w;
    ft_b_aligned_ = dst_ft_b;
    out_w_aligned_ = dst_out_w;
    path_ = path;
    loaded_ = true;
    return true;
}

void Network::dump_info(std::ostream& os) const {
    if (!loaded_) {
        os << "nnue unloaded\n";
        return;
    }
    os << "nnue loaded path=" << path_
       << " ver=" << hdr_.version
       << " schema=" << hdr_.feature_schema_ver
       << " features=" << hdr_.num_features
       << " hidden=" << hdr_.hidden_size
       << " persp=" << static_cast<int>(hdr_.persp_mode)
       << " act=" << (hdr_.activation == ACT_PAIRWISE ? "PairwiseMul" : (hdr_.activation == ACT_SCRELU ? "SCReLU" : "CReLU"))
       << " buckets=" << static_cast<int>(hdr_.num_buckets)
       << " pyr=" << static_cast<int>(hdr_.pyr_mode)
       << " cnt=" << static_cast<int>(hdr_.cnt_mode)
       << " quiet=" << static_cast<int>(hdr_.quiet_mode)
       << " hl=" << static_cast<int>(hdr_.hl_mode)
       << " triad=" << static_cast<int>(hdr_.triad_mode)
       << " siege=" << static_cast<int>(hdr_.siege_mode)
       << " qa=" << hdr_.qa << " qb=" << hdr_.qb << " scale=" << hdr_.scale_cp
       << " simd=" << (using_avx2() ? "AVX2" : "SCALAR") << "\n";
}

int Network::select_bucket(const Position& pos) const noexcept {
    int base = 0;
    if (hdr_.bucket_mode != BUCKET_NONE) {
        int max_b = std::max<int>(pos.st->cap_bodies[0], pos.st->cap_bodies[1]);
        int max_v = std::max<int>(pos.st->cap_value[0], pos.st->cap_value[1]);
        if (max_b >= 6 || max_v >= 360) base = 3;
        else if (max_b >= 4 || max_v >= 220) base = 2;
        else if (max_b >= 2 || max_v >= 100) base = 1;
        else base = 0;

        if (hdr_.bucket_mode == BUCKET_URGENCY8) {
            int max_eh = std::max<int>(pos.enemy_half_count[0], pos.enemy_half_count[1]);
            if (max_eh >= 3) base += 4;
        }
    }
    if (hdr_.persp_mode == PERSP_SINGLE && (hdr_.flags & 1)) {
        return pos.side_to_move * (hdr_.num_buckets / 2) + base;
    }
    return base;
}

int Network::extract_features(const Position& pos, int persp, int* out_idx, int max_out) const noexcept {
    int n = 0;
    auto push = [&](int f) noexcept {
        if (n < max_out) out_idx[n++] = f;
    };

    const bool is_single = (hdr_.persp_mode == PERSP_SINGLE);
    const bool is_shared = (hdr_.persp_mode == PERSP_DUAL_ASYM_SHARED);
    const int p = is_single ? WHITE : persp;

    for (int pid = 0; pid < NUM_PIECES; ++pid) {
        int sq = pos.piece_sq[pid];
        if (sq < 0) continue;
        const auto& ps = PIECE_SPECS[pid];
        int enemy = is_single ? 0 : ((ps.color != p) ? 1 : 0);
        int rsq = is_single ? sq : rel_sq(sq, p);

        push(layout_.base_piece_sq + (enemy * NUM_PIECES + pid) * NUM_SQUARES + rsq);

        if (is_shared) {
            push(layout_.shape_sq_off + (enemy * 4 + ps.shape) * NUM_SQUARES + rsq);
            int val = (ps.shape == SHAPE_PYRAMID) ? PYR_TOTAL[ps.color][pos.piece_mask[pid]] : ps.value;
            int vb = value_bucket(val);
            push(layout_.val_rank_off + (enemy * 6 + vb) * RANKS + (rsq >> 3));
        }

        if (ps.shape == SHAPE_PYRAMID && hdr_.pyr_mode >= 1) {
            uint8_t mask = pos.piece_mask[pid];
            int cnt = PYR_LAYER_COUNT[ps.color];
            int goff = PYR_GLOBAL_OFFSET[ps.color];
            for (int li = 0; li < cnt; ++li) {
                if ((mask >> li) & 1) {
                    int g = goff + li;
                    push(layout_.pyr_bits_off + (enemy * TOTAL_PYR_LAYERS + g));
                    if (hdr_.pyr_mode >= 2) {
                        push(layout_.pyr_sq_off + (enemy * TOTAL_PYR_LAYERS + g) * NUM_SQUARES + rsq);
                    }
                }
            }
        }
    }

    if (hdr_.cnt_mode >= 1) {
        for (int c = 0; c < 2; ++c) {
            int enemy = is_single ? c : ((c != p) ? 1 : 0);
            int cb = pos.st->cap_bodies[c];
            int cv = pos.st->cap_value[c];
            int nb = std::min(7, cb);
            for (int t = 0; t < nb; ++t) {
                push(layout_.cap_bodies_off + enemy * 7 + t);
            }
            for (int t = 0; t < 24; ++t) {
                if (cv >= CAP_VAL_THRESHOLDS[t]) push(layout_.cap_value_off + enemy * 24 + t);
                else break;
            }
            if (hdr_.cnt_mode >= 2) {
                int eh = std::min(6, static_cast<int>(pos.enemy_half_count[c]));
                for (int t = 0; t < eh; ++t) {
                    push(layout_.enemy_half_off + enemy * 6 + t);
                }
            }
        }
    }

    if (hdr_.quiet_mode >= 1) {
        int qc = pos.st->no_capture_plies;
        for (int t = 0; t < 8; ++t) {
            if (qc >= QUIET_THRESHOLDS[t]) push(layout_.quiet_off + t);
            else break;
        }
    }
    if (hdr_.hl_mode >= 1) {
        for (int c = 0; c < 2; ++c) {
            int enemy = is_single ? c : ((c != p) ? 1 : 0);
            uint8_t cnt[38] = {};
            Bitboard eh_occ = pos.occ_color[c] & (c == WHITE ? BB_BLACK_HALF : BB_WHITE_HALF);
            while (eh_occ) {
                int sq = eh_occ.pop_lsb();
                for (int k = 0; k < 4; ++k) {
                    uint8_t li = SQ_TO_HALF_LINES[sq][k];
                    if (li != 0xFF) ++cnt[li];
                }
            }
            for (int li = 0; li < 38; ++li) {
                if (cnt[li] >= 2) push(layout_.hl_off + (enemy * 2 + 0) * 38 + li);
                if (cnt[li] >= 3) push(layout_.hl_off + (enemy * 2 + 1) * 38 + li);
            }
        }
    }
    if (hdr_.triad_mode >= 1) {
        for (int c = 0; c < 2; ++c) {
            int enemy = is_single ? c : ((c != p) ? 1 : 0);
            TriadState ts = compute_triad_state(pos, c);
            uint64_t lm = ts.live_lines;
            while (lm) { int li = lsb64(lm); lm &= lm - 1; push(layout_.triad_off + (enemy * 2 + 0) * 38 + li); }
            uint64_t em = ts.eh_lines;
            while (em) { int li = lsb64(em); em &= em - 1; push(layout_.triad_off + (enemy * 2 + 1) * 38 + li); }
            for (int b = 0; b < 9; ++b) {
                if ((ts.glob >> b) & 1u) push(layout_.triad_off + 152 + enemy * 9 + b);
            }
            for (int pr = 0; pr < 3; ++pr) {
                if ((ts.glob >> (9 + pr)) & 1u) push(layout_.triad_off + 170 + enemy * 3 + pr);
            }
        }
    }
    if (hdr_.siege_mode >= 1) {
        for (int c = 0; c < 2; ++c) {
            int enemy = is_single ? c : ((c != p) ? 1 : 0);
            uint8_t sb = compute_siege_bits(pos, c);
            for (int k = 0; k < 6; ++k) {
                if ((sb >> k) & 1u) push(layout_.siege_off + enemy * 6 + k);
            }
        }
    }
    return n;
}

void Network::add_feature(int feat_idx, int16_t* acc) const noexcept {
    const int H = hdr_.hidden_size;
    const int16_t* row = ft_w_aligned_ + static_cast<size_t>(feat_idx) * ft_w_stride_;
#if RITH_NNUE_USE_AVX2
    for (int i = 0; i < H; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, w));
    }
#else
    for (int i = 0; i < H; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + row[i]);
    }
#endif
}

void Network::sub_feature(int feat_idx, int16_t* acc) const noexcept {
    const int H = hdr_.hidden_size;
    const int16_t* row = ft_w_aligned_ + static_cast<size_t>(feat_idx) * ft_w_stride_;
#if RITH_NNUE_USE_AVX2
    for (int i = 0; i < H; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, w));
    }
#else
    for (int i = 0; i < H; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - row[i]);
    }
#endif
}

void Network::refresh_accumulator(const Position& pos, int persp, int16_t* acc) const noexcept {
    const int H = hdr_.hidden_size;
    std::memcpy(acc, ft_b_aligned_, static_cast<size_t>(H) * sizeof(int16_t));
    int feats[640];
    int nf = extract_features(pos, persp, feats, 640);
    for (int i = 0; i < nf; ++i) {
        add_feature(feats[i], acc);
    }
}

int32_t Network::forward_output(const int16_t* acc_stm, const int16_t* acc_nstm,
                                int stm, int bucket) const noexcept {
    (void)stm;
    const int H = hdr_.hidden_size;
    const int out_per_persp = (hdr_.activation == ACT_PAIRWISE) ? (H / 2) : H;
    const int qa = hdr_.qa;
    const int qb = hdr_.qb;
    const int16_t* out_w = out_w_aligned_ + static_cast<size_t>(bucket) * hdr_.num_persp * out_per_persp;
    int64_t total = 0;

    auto dot_chunk = [&](const int16_t* acc, const int16_t* w) noexcept {
#if RITH_NNUE_USE_AVX2
        const __m256i zero = _mm256_setzero_si256();
        const __m256i v_qa = _mm256_set1_epi16(static_cast<int16_t>(qa));
        __m256i sum32 = _mm256_setzero_si256();
        if (hdr_.activation == ACT_PAIRWISE) {
            const int half = H / 2;
            for (int i = 0; i < half; i += 16) {
                __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
                c1 = _mm256_min_epi16(_mm256_max_epi16(c1, zero), v_qa);
                __m256i c2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i));
                c2 = _mm256_min_epi16(_mm256_max_epi16(c2, zero), v_qa);
                __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
                __m256i vc1w = _mm256_mullo_epi16(c1, vw);
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(vc1w, c2));
            }
        } else if (hdr_.activation == ACT_SCRELU) {
            for (int i = 0; i < H; i += 16) {
                __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
                va = _mm256_max_epi16(va, zero);
                va = _mm256_min_epi16(va, v_qa);
                __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
                __m256i vaw = _mm256_mullo_epi16(va, vw);
                __m256i prod = _mm256_madd_epi16(vaw, va);
                sum32 = _mm256_add_epi32(sum32, prod);
            }
        } else {
            for (int i = 0; i < H; i += 16) {
                __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
                va = _mm256_max_epi16(va, zero);
                va = _mm256_min_epi16(va, v_qa);
                __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
                __m256i prod = _mm256_madd_epi16(va, vw);
                sum32 = _mm256_add_epi32(sum32, prod);
            }
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum32);
        for (int k = 0; k < 8; ++k) total += lanes[k];
#else
        if (hdr_.activation == ACT_PAIRWISE) {
            const int half = H / 2;
            for (int i = 0; i < half; ++i) {
                int32_t c1 = acc[i];
                if (c1 < 0) c1 = 0; else if (c1 > qa) c1 = qa;
                int32_t c2 = acc[half + i];
                if (c2 < 0) c2 = 0; else if (c2 > qa) c2 = qa;
                total += static_cast<int64_t>(c1 * static_cast<int32_t>(w[i])) * c2;
            }
        } else if (hdr_.activation == ACT_SCRELU) {
            for (int i = 0; i < H; ++i) {
                int32_t a = acc[i];
                if (a < 0) a = 0;
                else if (a > qa) a = qa;
                total += static_cast<int64_t>(a * static_cast<int32_t>(w[i])) * a;
            }
        } else {
            for (int i = 0; i < H; ++i) {
                int32_t a = acc[i];
                if (a < 0) a = 0;
                else if (a > qa) a = qa;
                total += static_cast<int64_t>(a) * w[i];
            }
        }
#endif
    };

    dot_chunk(acc_stm, out_w);
    if (hdr_.num_persp == 2) {
        dot_chunk(acc_nstm, out_w + out_per_persp);
    }

    int64_t b = out_bias_[static_cast<size_t>(bucket)];
    int64_t out_cp = 0;
    if (hdr_.activation == ACT_SCRELU || hdr_.activation == ACT_PAIRWISE) {
        // out_bias stored quantized at scale (QA * QB); total is at scale (QA * QA * QB)
        int64_t scaled = total + b * qa;
        int64_t denom = static_cast<int64_t>(qa) * qa * qb;
        out_cp = (scaled * hdr_.scale_cp) / denom;
    } else {
        int64_t scaled = total + b;
        int64_t denom = static_cast<int64_t>(qa) * qb;
        out_cp = (scaled * hdr_.scale_cp) / denom;
    }

    if (out_cp > WIN_BOUND - 10) out_cp = WIN_BOUND - 10;
    if (out_cp < -(WIN_BOUND - 10)) out_cp = -(WIN_BOUND - 10);
    return static_cast<int32_t>(out_cp);
}

int32_t Network::evaluate_raw(const Position& pos) const noexcept {
    if (!loaded_) return 0;
    alignas(32) int16_t acc[2][RNNUE_MAX_HIDDEN];
    const int stm = pos.side_to_move;
    const int bucket = select_bucket(pos);
    if (hdr_.persp_mode == PERSP_SINGLE) {
        refresh_accumulator(pos, WHITE, acc[0]);
        return forward_output(acc[0], nullptr, stm, bucket);
    }
    refresh_accumulator(pos, WHITE, acc[0]);
    refresh_accumulator(pos, BLACK, acc[1]);
    return forward_output(acc[stm], acc[stm ^ 1], stm, bucket);
}

int32_t Network::evaluate_full(const Position& pos) const noexcept {
    if (!loaded_) return 0;
    if (pos.st->outcome.status == STATUS_DRAW) return 0;
    if (pos.st->outcome.status == STATUS_WIN) {
        return (pos.st->outcome.winner == pos.side_to_move) ? (WIN_SCORE - 1) : -(WIN_SCORE - 1);
    }
    return evaluate_raw(pos);
}

bool AccStack::slot_matches(const AccSlot& s, const Position& pos, const StateInfo* st, int stm) const noexcept {
    (void)pos;
    return s.valid
        && s.st_ptr == st
        && s.hash == st->hash
        && s.cap_bodies[0] == st->cap_bodies[0]
        && s.cap_bodies[1] == st->cap_bodies[1]
        && s.cap_value[0] == st->cap_value[0]
        && s.cap_value[1] == st->cap_value[1]
        && s.quiet_clock == st->no_capture_plies
        && s.side_to_move == static_cast<uint8_t>(stm);
}

void AccStack::stamp_slot(AccSlot& s, const StateInfo* st, int stm) const noexcept {
    s.st_ptr = st;
    s.hash = st->hash;
    s.cap_bodies[0] = st->cap_bodies[0];
    s.cap_bodies[1] = st->cap_bodies[1];
    s.cap_value[0] = st->cap_value[0];
    s.cap_value[1] = st->cap_value[1];
    s.eh_count[0] = 0;
    s.eh_count[1] = 0;
    s.quiet_clock = st->no_capture_plies;
    s.side_to_move = static_cast<uint8_t>(stm);
    s.valid = 1;
}

void AccStack::apply_step_delta(const Position& pos, const AccSlot& prev_slot, AccSlot& cur_slot,
                                const StateInfo* cur_st, int prev_stm, int cur_stm) const noexcept {
    (void)prev_stm;
    (void)cur_stm;
    const Header& hdr = net->header();
    const Network::Layout& lay = net->layout();
    const int H = hdr.hidden_size;
    const int num_p = hdr.num_persp;
    const bool is_single = (hdr.persp_mode == PERSP_SINGLE);
    const bool is_shared = (hdr.persp_mode == PERSP_DUAL_ASYM_SHARED);
    const StateInfo* prev_st = cur_st->prev;

    // Compute exact post-step enemy-half counts and half-line counts from prev_slot + StateInfo delta
    uint8_t new_eh[2] = {prev_slot.eh_count[0], prev_slot.eh_count[1]};
    uint8_t touched_hl[2][38] = {};
    bool triad_dirty[2] = {false, false};
    bool board_changed = (cur_st->moved_from >= 0 && cur_st->moved_pid >= 0) || (cur_st->num_captures > 0);
    if (hdr.hl_mode >= 1) {
        std::memcpy(cur_slot.hl_cnt, prev_slot.hl_cnt, sizeof(cur_slot.hl_cnt));
    }
    auto bump_hl = [&](int color, int sq, int delta) noexcept {
        if (hdr.hl_mode < 1 || !is_enemy_half(color, sq)) return;
        for (int k = 0; k < 4; ++k) {
            uint8_t li = SQ_TO_HALF_LINES[sq][k];
            if (li != 0xFF) {
                cur_slot.hl_cnt[color][li] = static_cast<uint8_t>(static_cast<int>(cur_slot.hl_cnt[color][li]) + delta);
                touched_hl[color][li] = 1;
            }
        }
    };
    if (cur_st->moved_from >= 0 && cur_st->moved_pid >= 0) {
        int mc = PIECE_SPECS[cur_st->moved_pid].color;
        if (is_enemy_half(mc, cur_st->moved_from)) { --new_eh[mc]; bump_hl(mc, cur_st->moved_from, -1); triad_dirty[mc] = true; }
        if (is_enemy_half(mc, cur_st->moved_to)) { ++new_eh[mc]; bump_hl(mc, cur_st->moved_to, +1); triad_dirty[mc] = true; }
    }
    for (int i = 0; i < cur_st->num_captures; ++i) {
        const CaptureUndo& u = cur_st->captures[i];
        int cc = PIECE_SPECS[u.pid].color;
        triad_dirty[cc] = true; // capture or pyramid peel changes alive_val / piece_value
        if (u.new_pyr_mask == 0) {
            if (is_enemy_half(cc, u.sq)) { --new_eh[cc]; bump_hl(cc, u.sq, -1); }
        }
    }
    cur_slot.eh_count[0] = new_eh[0];
    cur_slot.eh_count[1] = new_eh[1];

    if (hdr.triad_mode >= 1) {
        for (int c = 0; c < 2; ++c) {
            if (triad_dirty[c]) {
                TriadState ts = compute_triad_state(pos, c);
                cur_slot.triad_live[c] = ts.live_lines;
                cur_slot.triad_eh[c] = ts.eh_lines;
                cur_slot.triad_glob[c] = ts.glob;
            } else {
                cur_slot.triad_live[c] = prev_slot.triad_live[c];
                cur_slot.triad_eh[c] = prev_slot.triad_eh[c];
                cur_slot.triad_glob[c] = prev_slot.triad_glob[c];
            }
        }
    }
    if (hdr.siege_mode >= 1) {
        if (board_changed) {
            update_siege_incremental(pos, prev_slot, cur_slot, cur_st);
        } else {
            std::memcpy(cur_slot.piece_siege, prev_slot.piece_siege, sizeof(cur_slot.piece_siege));
            std::memcpy(cur_slot.siege_tot, prev_slot.siege_tot, sizeof(cur_slot.siege_tot));
            cur_slot.siege_bits[0] = prev_slot.siege_bits[0];
            cur_slot.siege_bits[1] = prev_slot.siege_bits[1];
        }
    }

    for (int p = 0; p < num_p; ++p) {
        std::memcpy(cur_slot.values[p], prev_slot.values[p], static_cast<size_t>(H) * sizeof(int16_t));
        int16_t* acc = cur_slot.values[p];

        auto update_piece_at = [&](int pid, int sq, uint8_t pyr_mask, bool is_add) noexcept {
            const auto& ps = PIECE_SPECS[pid];
            int enemy = is_single ? 0 : ((ps.color != p) ? 1 : 0);
            int rsq = is_single ? sq : rel_sq(sq, p);
            int f_base = lay.base_piece_sq + (enemy * NUM_PIECES + pid) * NUM_SQUARES + rsq;
            if (is_add) net->add_feature(f_base, acc); else net->sub_feature(f_base, acc);
            if (is_shared) {
                int f_sh = lay.shape_sq_off + (enemy * 4 + ps.shape) * NUM_SQUARES + rsq;
                int val = (ps.shape == SHAPE_PYRAMID) ? PYR_TOTAL[ps.color][pyr_mask] : ps.value;
                int f_vr = lay.val_rank_off + (enemy * 6 + value_bucket(val)) * RANKS + (rsq >> 3);
                if (is_add) {
                    net->add_feature(f_sh, acc);
                    net->add_feature(f_vr, acc);
                } else {
                    net->sub_feature(f_sh, acc);
                    net->sub_feature(f_vr, acc);
                }
            }
            if (ps.shape == SHAPE_PYRAMID && hdr.pyr_mode >= 1) {
                int cnt = PYR_LAYER_COUNT[ps.color];
                int goff = PYR_GLOBAL_OFFSET[ps.color];
                for (int li = 0; li < cnt; ++li) {
                    if ((pyr_mask >> li) & 1) {
                        int g = goff + li;
                        int fb = lay.pyr_bits_off + (enemy * TOTAL_PYR_LAYERS + g);
                        if (is_add) net->add_feature(fb, acc); else net->sub_feature(fb, acc);
                        if (hdr.pyr_mode >= 2) {
                            int fs = lay.pyr_sq_off + (enemy * TOTAL_PYR_LAYERS + g) * NUM_SQUARES + rsq;
                            if (is_add) net->add_feature(fs, acc); else net->sub_feature(fs, acc);
                        }
                    }
                }
            }
        };

        // 1. Moved piece delta (ACT_MOVE / ACT_FLY)
        if (cur_st->moved_from >= 0 && cur_st->moved_pid >= 0) {
            int fsq = cur_st->moved_from;
            int tsq = cur_st->moved_to;
            int pid = cur_st->moved_pid;
            uint8_t pm = cur_st->moved_pyr_mask;
            const auto& ps = PIECE_SPECS[pid];
            int enemy = is_single ? 0 : ((ps.color != p) ? 1 : 0);
            int r_from = is_single ? fsq : rel_sq(fsq, p);
            int r_to = is_single ? tsq : rel_sq(tsq, p);

            net->sub_feature(lay.base_piece_sq + (enemy * NUM_PIECES + pid) * NUM_SQUARES + r_from, acc);
            net->add_feature(lay.base_piece_sq + (enemy * NUM_PIECES + pid) * NUM_SQUARES + r_to, acc);

            if (is_shared) {
                net->sub_feature(lay.shape_sq_off + (enemy * 4 + ps.shape) * NUM_SQUARES + r_from, acc);
                net->add_feature(lay.shape_sq_off + (enemy * 4 + ps.shape) * NUM_SQUARES + r_to, acc);
                int rf = r_from >> 3, rt = r_to >> 3;
                if (rf != rt) {
                    int val = (ps.shape == SHAPE_PYRAMID) ? PYR_TOTAL[ps.color][pm] : ps.value;
                    int vb = value_bucket(val);
                    net->sub_feature(lay.val_rank_off + (enemy * 6 + vb) * RANKS + rf, acc);
                    net->add_feature(lay.val_rank_off + (enemy * 6 + vb) * RANKS + rt, acc);
                }
            }
            if (ps.shape == SHAPE_PYRAMID && hdr.pyr_mode >= 2) {
                int cnt = PYR_LAYER_COUNT[ps.color];
                int goff = PYR_GLOBAL_OFFSET[ps.color];
                for (int li = 0; li < cnt; ++li) {
                    if ((pm >> li) & 1) {
                        int g = goff + li;
                        net->sub_feature(lay.pyr_sq_off + (enemy * TOTAL_PYR_LAYERS + g) * NUM_SQUARES + r_from, acc);
                        net->add_feature(lay.pyr_sq_off + (enemy * TOTAL_PYR_LAYERS + g) * NUM_SQUARES + r_to, acc);
                    }
                }
            }
        }

        // 2. Capture deltas (exact before/after including pyramid peels partial & to 0!)
        for (int i = 0; i < cur_st->num_captures; ++i) {
            const CaptureUndo& u = cur_st->captures[i];
            const auto& ps = PIECE_SPECS[u.pid];
            if (ps.shape == SHAPE_PYRAMID && u.new_pyr_mask != 0) {
                // Partial peel: piece stays on square, only cleared layer bit(s) & maybe val_bucket change
                int enemy = is_single ? 0 : ((ps.color != p) ? 1 : 0);
                int rsq = is_single ? u.sq : rel_sq(u.sq, p);
                uint8_t removed_bits = static_cast<uint8_t>(u.prev_pyr_mask & ~u.new_pyr_mask);
                if (hdr.pyr_mode >= 1) {
                    int cnt = PYR_LAYER_COUNT[ps.color];
                    int goff = PYR_GLOBAL_OFFSET[ps.color];
                    for (int li = 0; li < cnt; ++li) {
                        if ((removed_bits >> li) & 1) {
                            int g = goff + li;
                            net->sub_feature(lay.pyr_bits_off + (enemy * TOTAL_PYR_LAYERS + g), acc);
                            if (hdr.pyr_mode >= 2) {
                                net->sub_feature(lay.pyr_sq_off + (enemy * TOTAL_PYR_LAYERS + g) * NUM_SQUARES + rsq, acc);
                            }
                        }
                    }
                }
                if (is_shared) {
                    int vb_old = value_bucket(PYR_TOTAL[ps.color][u.prev_pyr_mask]);
                    int vb_new = value_bucket(PYR_TOTAL[ps.color][u.new_pyr_mask]);
                    if (vb_old != vb_new) {
                        net->sub_feature(lay.val_rank_off + (enemy * 6 + vb_old) * RANKS + (rsq >> 3), acc);
                        net->add_feature(lay.val_rank_off + (enemy * 6 + vb_new) * RANKS + (rsq >> 3), acc);
                    }
                }
            } else {
                update_piece_at(u.pid, u.sq, u.prev_pyr_mask, false);
            }
        }

        // 3. Common Victory counter deltas (thermometer flips)
        if (hdr.cnt_mode >= 1 && prev_st != nullptr) {
            for (int c = 0; c < 2; ++c) {
                int enemy = is_single ? c : ((c != p) ? 1 : 0);
                int b_old = std::min(7, static_cast<int>(prev_st->cap_bodies[c]));
                int b_new = std::min(7, static_cast<int>(cur_st->cap_bodies[c]));
                for (int t = b_old; t < b_new; ++t) net->add_feature(lay.cap_bodies_off + enemy * 7 + t, acc);
                for (int t = b_new; t < b_old; ++t) net->sub_feature(lay.cap_bodies_off + enemy * 7 + t, acc);

                int v_old = prev_st->cap_value[c];
                int v_new = cur_st->cap_value[c];
                if (v_old != v_new) {
                    for (int t = 0; t < 24; ++t) {
                        bool was = v_old >= CAP_VAL_THRESHOLDS[t];
                        bool now = v_new >= CAP_VAL_THRESHOLDS[t];
                        if (now && !was) net->add_feature(lay.cap_value_off + enemy * 24 + t, acc);
                        else if (was && !now) net->sub_feature(lay.cap_value_off + enemy * 24 + t, acc);
                    }
                }
                if (hdr.cnt_mode >= 2) {
                    int eh_old = std::min(6, static_cast<int>(prev_slot.eh_count[c]));
                    int eh_new = std::min(6, static_cast<int>(new_eh[c]));
                    for (int t = eh_old; t < eh_new; ++t) net->add_feature(lay.enemy_half_off + enemy * 6 + t, acc);
                    for (int t = eh_new; t < eh_old; ++t) net->sub_feature(lay.enemy_half_off + enemy * 6 + t, acc);
                }
            }
        }

        // 4. Quiet-clock thermometer deltas
        if (hdr.quiet_mode >= 1 && prev_st != nullptr) {
            int q_old = prev_st->no_capture_plies;
            int q_new = cur_st->no_capture_plies;
            if (q_old != q_new) {
                for (int t = 0; t < 8; ++t) {
                    bool was = q_old >= QUIET_THRESHOLDS[t];
                    bool now = q_new >= QUIET_THRESHOLDS[t];
                    if (now && !was) net->add_feature(lay.quiet_off + t, acc);
                    else if (was && !now) net->sub_feature(lay.quiet_off + t, acc);
                }
            }
        }

        // 5. Half-line collinear occupancy deltas
        if (hdr.hl_mode >= 1) {
            for (int c = 0; c < 2; ++c) {
                int enemy = is_single ? c : ((c != p) ? 1 : 0);
                for (int li = 0; li < 38; ++li) {
                    if (!touched_hl[c][li]) continue;
                    int c_old = prev_slot.hl_cnt[c][li];
                    int c_new = cur_slot.hl_cnt[c][li];
                    if (c_old < 2 && c_new >= 2) net->add_feature(lay.hl_off + (enemy * 2 + 0) * 38 + li, acc);
                    else if (c_old >= 2 && c_new < 2) net->sub_feature(lay.hl_off + (enemy * 2 + 0) * 38 + li, acc);
                    if (c_old < 3 && c_new >= 3) net->add_feature(lay.hl_off + (enemy * 2 + 1) * 38 + li, acc);
                    else if (c_old >= 3 && c_new < 3) net->sub_feature(lay.hl_off + (enemy * 2 + 1) * 38 + li, acc);
                }
            }
        }

        // 6. Exact 2-of-3 AP/GP/HP triad & 3-of-3 off-line deltas
        if (hdr.triad_mode >= 1) {
            for (int c = 0; c < 2; ++c) {
                if (!triad_dirty[c]) continue;
                int enemy = is_single ? c : ((c != p) ? 1 : 0);
                emit_triad_diff(net, lay.triad_off, enemy,
                                prev_slot.triad_live[c], cur_slot.triad_live[c],
                                prev_slot.triad_eh[c], cur_slot.triad_eh[c],
                                prev_slot.triad_glob[c], cur_slot.triad_glob[c], acc);
            }
        }

        // 7. Exact Siege / near-Siege deltas
        if (hdr.siege_mode >= 1 && board_changed) {
            for (int c = 0; c < 2; ++c) {
                if (prev_slot.siege_bits[c] == cur_slot.siege_bits[c]) continue;
                int enemy = is_single ? c : ((c != p) ? 1 : 0);
                emit_siege_diff(net, lay.siege_off, enemy, prev_slot.siege_bits[c], cur_slot.siege_bits[c], acc);
            }
        }
    }
}

int32_t AccStack::evaluate(const Position& pos, int ply) noexcept {
    if (!net || !net->is_loaded()) return 0;
    if (pos.st->outcome.status == STATUS_DRAW) return 0;
    if (pos.st->outcome.status == STATUS_WIN) {
        return (pos.st->outcome.winner == pos.side_to_move) ? (WIN_SCORE - 1) : -(WIN_SCORE - 1);
    }

    if (ply < 0 || ply >= RNNUE_STACK_SIZE) {
        return net->evaluate_full(pos);
    }

    const int stm = pos.side_to_move;
    const StateInfo* cur = pos.st;
    AccSlot& target = slots[ply];

    if (!slot_matches(target, pos, cur, stm)) {
        // Walk up to find a valid cached ancestor (max 6 steps before cheaper full refresh)
        const StateInfo* chain[8];
        int chain_stm[8];
        int chain_ply[8];
        int depth_back = 0;
        const StateInfo* p = cur;
        int p_stm = stm;
        int p_ply = ply;

        bool found_ancestor = false;
        while (p->prev != nullptr && p_ply > 0 && depth_back < 6) {
            chain[depth_back] = p;
            chain_stm[depth_back] = p_stm;
            chain_ply[depth_back] = p_ply;
            ++depth_back;
            p = p->prev;
            p_stm ^= 1;
            --p_ply;
            if (slot_matches(slots[p_ply], pos, p, p_stm)) {
                found_ancestor = true;
                break;
            }
        }

        bool need_pos_cur = (net->header().triad_mode >= 1 || net->header().siege_mode >= 1);
        if (found_ancestor && (!need_pos_cur || depth_back == 1)) {
            for (int k = depth_back - 1; k >= 0; --k) {
                int cp = chain_ply[k];
                int pp = cp - 1;
                apply_step_delta(pos, slots[pp], slots[cp], chain[k], chain_stm[k] ^ 1, chain_stm[k]);
                uint8_t eh0 = slots[cp].eh_count[0], eh1 = slots[cp].eh_count[1];
                stamp_slot(slots[cp], chain[k], chain_stm[k]);
                slots[cp].eh_count[0] = eh0;
                slots[cp].eh_count[1] = eh1;
            }
        } else {
            if (net->header().persp_mode == PERSP_SINGLE) {
                net->refresh_accumulator(pos, WHITE, target.values[0]);
            } else {
                net->refresh_accumulator(pos, WHITE, target.values[0]);
                net->refresh_accumulator(pos, BLACK, target.values[1]);
            }
            stamp_slot(target, cur, stm);
            target.eh_count[0] = static_cast<uint8_t>(pos.enemy_half_count[0]);
            target.eh_count[1] = static_cast<uint8_t>(pos.enemy_half_count[1]);
            if (net->header().hl_mode >= 1) {
                std::memset(target.hl_cnt, 0, sizeof(target.hl_cnt));
                for (int c = 0; c < 2; ++c) {
                    Bitboard eh_occ = pos.occ_color[c] & (c == WHITE ? BB_BLACK_HALF : BB_WHITE_HALF);
                    while (eh_occ) {
                        int sq = eh_occ.pop_lsb();
                        for (int k = 0; k < 4; ++k) {
                            uint8_t li = SQ_TO_HALF_LINES[sq][k];
                            if (li != 0xFF) ++target.hl_cnt[c][li];
                        }
                    }
                }
            }
            if (net->header().triad_mode >= 1) {
                for (int c = 0; c < 2; ++c) {
                    TriadState ts = compute_triad_state(pos, c);
                    target.triad_live[c] = ts.live_lines;
                    target.triad_eh[c] = ts.eh_lines;
                    target.triad_glob[c] = ts.glob;
                }
            }
            if (net->header().siege_mode >= 1) {
                init_siege_slot(pos, target);
            }
        }
    }

    const int bucket = net->select_bucket(pos);
    if (net->header().persp_mode == PERSP_SINGLE) {
        return net->forward_output(target.values[0], nullptr, stm, bucket);
    }
    return net->forward_output(target.values[stm], target.values[stm ^ 1], stm, bucket);
}

bool AccStack::verify_accumulator_parity(const Position& pos, int ply) noexcept {
    if (!net || !net->is_loaded() || ply < 0 || ply >= RNNUE_STACK_SIZE) return true;
    int32_t inc_eval = evaluate(pos, ply);
    int32_t full_eval = net->evaluate_full(pos);
    if (inc_eval != full_eval) return false;

    const int H = net->header().hidden_size;
    const int num_p = net->header().num_persp;
    alignas(32) int16_t ref[2][RNNUE_MAX_HIDDEN];
    for (int p = 0; p < num_p; ++p) {
        net->refresh_accumulator(pos, p, ref[p]);
        if (std::memcmp(ref[p], slots[ply].values[p], static_cast<size_t>(H) * sizeof(int16_t)) != 0) {
            return false;
        }
    }
    return true;
}

// Parity CLI sample format:
//   magic "RPAR" (4B), u32 version=1, u32 count, u32 reserved
//   For each record (80B):
//     u8 stm, u8 w_pyr_mask, u8 b_pyr_mask, u8 quiet_clock
//     u8 cap_bodies[2], u16 cap_value[2]
//     u8 sq[48]
//     f32 ref_float_cp, i32 ref_quant_cp, u8 pad[16]  (wait: 4+2+4+48+4+4+14 = 80B)
int run_parity_cli(const Network& net, const std::string& sample_path) {
    if (!net.is_loaded()) {
        std::cerr << "error nnue_not_loaded\n";
        return 1;
    }
    std::ifstream ifs(sample_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "error cannot_open_parity_sample " << sample_path << "\n";
        return 1;
    }
    char magic[4]{};
    uint32_t ver = 0, count = 0, reserved = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&count), 4);
    ifs.read(reinterpret_cast<char*>(&reserved), 4);
    if (!ifs || std::memcmp(magic, "RPAR", 4) != 0 || ver != 1 || count == 0) {
        std::cerr << "error invalid_parity_header\n";
        return 1;
    }

#pragma pack(push, 1)
    struct ParityRec {
        uint8_t stm;
        uint8_t w_pyr_mask;
        uint8_t b_pyr_mask;
        uint8_t quiet_clock;
        uint8_t cap_bodies[2];
        uint16_t cap_value[2];
        uint8_t sq[NUM_PIECES];
        float ref_float_cp;
        int32_t ref_quant_cp;
        uint8_t pad[14];
    };
#pragma pack(pop)
    static_assert(sizeof(ParityRec) == 80, "ParityRec must be 80 bytes");

    double sum_abs_qf = 0.0;
    double max_abs_qf = 0.0;
    int32_t max_abs_qq = 0;
    int exact_qq = 0;
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    int overflow_count = 0;

    std::vector<int16_t> acc_buf(RNNUE_MAX_HIDDEN * 2);
    Position pos;
    StateInfo root;
    const int H = net.header().hidden_size;
    const int num_p = net.header().num_persp;

    for (uint32_t i = 0; i < count; ++i) {
        ParityRec r{};
        if (!ifs.read(reinterpret_cast<char*>(&r), sizeof(ParityRec))) {
            std::cerr << "error truncated_parity_record " << i << "\n";
            return 1;
        }
        pos.set_empty(root, r.stm);
        for (int pid = 0; pid < NUM_PIECES; ++pid) {
            if (r.sq[pid] < NUM_SQUARES) {
                uint8_t pm = (pid == 13) ? r.w_pyr_mask : (pid == 43 ? r.b_pyr_mask : 0);
                pos.place_piece(r.sq[pid], pid, pm);
            }
        }
        pos.finalize_setup(root, r.stm,
                           r.cap_bodies[0], r.cap_value[0], 0,
                           r.cap_bodies[1], r.cap_value[1], 0,
                           r.quiet_clock);

        int32_t got = net.evaluate_raw(pos);
        // Check accumulator peak headroom against int16 overflow
        for (int p = 0; p < num_p; ++p) {
            alignas(32) int16_t acc[RNNUE_MAX_HIDDEN];
            net.refresh_accumulator(pos, p, acc);
            for (int h = 0; h < H; ++h) {
                if (std::abs(static_cast<int>(acc[h])) >= 30000) ++overflow_count;
            }
        }

        int32_t dqq = std::abs(got - r.ref_quant_cp);
        if (dqq == 0) ++exact_qq;
        if (dqq > max_abs_qq) max_abs_qq = dqq;

        double df = std::abs(static_cast<double>(got) - static_cast<double>(r.ref_float_cp));
        sum_abs_qf += df;
        if (df > max_abs_qf) max_abs_qf = df;

        double x = r.ref_float_cp;
        double y = static_cast<double>(got);
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
    }

    double n = static_cast<double>(count);
    double num = n * sxy - sx * sy;
    double den = std::sqrt(std::max(0.0, (n * sxx - sx * sx) * (n * syy - sy * sy)));
    double pearson = (den > 1e-12) ? (num / den) : 0.0;

    std::cout << std::fixed << std::setprecision(6)
              << "nnue_parity simd=" << (Network::using_avx2() ? "AVX2" : "SCALAR")
              << " count=" << count
              << " exact_quant_match=" << exact_qq << "/" << count
              << " max_quant_diff=" << max_abs_qq
              << " mean_abs_err_vs_float=" << (sum_abs_qf / n)
              << " max_abs_err_vs_float=" << max_abs_qf
              << " pearson_r=" << pearson
              << " acc_near_overflow=" << overflow_count
              << std::endl;
    return (overflow_count == 0 && max_abs_qq == 0) ? 0 : 2;
}

} // namespace rith::nnue
