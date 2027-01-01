#include "datagen.h"

#include "eval.h"
#include "eval_params.h"
#include "movegen.h"
#include "position.h"
#include "search.h"
#include "tables.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace rith {
namespace {

constexpr int NUM_WIN_KINDS = 12;
constexpr int SCORE_HIST_BINS = 13;
constexpr int SCORE_CLAMP_LIMIT = 30000;
constexpr int WHITE_PYR_PID = 13;
constexpr int BLACK_PYR_PID = 43;

// Pure C++ SHA-256 (FIPS 180-4) for self-contained dataset manifest hashing.
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bit_count_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        bit_count_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            while (i < len && buf_len_ < 64) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            transform(data + i);
            i += 64;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    std::string final_hex() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((bit_count_ >> (i * 8)) & 0xFFu);
        }
        transform(buf_);

        static constexpr char HEX[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(HEX[(state_[i] >> shift) & 0xFu]);
            }
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
                 | (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t bit_count_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

static std::string compute_file_sha256(const std::string& path, bool& ok) {
    ok = false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    Sha256 h;
    std::vector<uint8_t> buf(1 << 20);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) h.update(buf.data(), static_cast<size_t>(got));
    }
    if (!ifs.eof() && ifs.fail()) return "";
    ok = true;
    return h.final_hex();
}

static uint32_t fnv1a_32(const std::string& s) noexcept {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string utc_timestamp_iso8601() {
    std::time_t now_t = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    gmtime_s(&tm_buf, &now_t);
#else
    gmtime_r(&now_t, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
    return std::string(buf);
}

static bool parse_u64_arg(const std::string& s, uint64_t& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0])) || s[0] == '-' || s[0] == '+') return false;
    try {
        size_t idx = 0;
        int base = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
        unsigned long long v = std::stoull(s, &idx, base);
        if (idx != s.size()) return false;
        out = static_cast<uint64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_i64_arg(const std::string& s, int64_t& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    try {
        size_t idx = 0;
        long long v = std::stoll(s, &idx, 10);
        if (idx != s.size()) return false;
        out = static_cast<int64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_range_u16(const std::string& s, uint16_t& lo, uint16_t& hi) {
    size_t dash = s.find('-');
    uint64_t a = 0, b = 0;
    if (dash == std::string::npos) {
        if (!parse_u64_arg(s, a) || a > 200) return false;
        lo = hi = static_cast<uint16_t>(a);
        return true;
    }
    if (!parse_u64_arg(s.substr(0, dash), a) || !parse_u64_arg(s.substr(dash + 1), b)) return false;
    if (a > b || b > 200) return false;
    lo = static_cast<uint16_t>(a);
    hi = static_cast<uint16_t>(b);
    return true;
}

static bool parse_double_arg(const std::string& s, double& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    try {
        size_t idx = 0;
        double v = std::stod(s, &idx);
        if (idx != s.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

struct DatagenOptions {
    std::string out_path;
    uint64_t games = 0;
    uint64_t target_positions = 0;
    uint32_t nodes = 4000;
    int max_depth = 20;
    int threads = 8;
    uint16_t rand_plies_min = 6;
    uint16_t rand_plies_max = 10;
    bool even_rand_plies = false;
    bool use_threat_ext = false;
    double endgame_frac = 0.0;
    uint16_t endgame_pieces_min = 6;
    uint16_t endgame_pieces_max = 26;
    double random_eps = 0.0;
    uint64_t seed = 0x5249544820261228ULL;
    std::string eval_mode_str = "classical";
    std::string eval_file;
    std::string eval_params_file;
    bool eval_tag_override = false;
    uint32_t eval_tag = 0;
    size_t hash_mb = 8;
    int adj_win_score = 3500;
    int adj_win_plies = 10;
    int adj_mate_plies = 2;
    int adj_draw_score = 25;
    int adj_draw_plies = 16;
    int adj_draw_min_ply = 100;
    bool keep_captures = true;
    bool filter_mates = false;
    bool dedup_game = true;
    int max_plies = 300;
    int min_ply_save = 0;
    double log_interval_s = 5.0;
    bool write_manifest = true;
    std::string cmd_line;
};

static const char* win_kind_name(int k) noexcept {
    switch (k) {
        case RBIN_WIN_PROPER_MAGNA:     return "proper_magna";
        case RBIN_WIN_PROPER_MAJOR:     return "proper_major";
        case RBIN_WIN_PROPER_EXCELL:    return "proper_excell";
        case RBIN_WIN_DE_CORPORE:       return "de_corpore";
        case RBIN_WIN_DE_BONIS:         return "de_bonis";
        case RBIN_WIN_STALEMATE:        return "stalemate";
        case RBIN_WIN_REPETITION:       return "repetition";
        case RBIN_WIN_QUIET_CLOCK:      return "quiet_clock";
        case RBIN_WIN_ADJUDICATED_WIN:  return "adjudicated_win";
        case RBIN_WIN_ADJUDICATED_DRAW: return "adjudicated_draw";
        case RBIN_WIN_MAX_PLIES_DRAW:   return "max_plies_draw";
        default:                        return "unknown";
    }
}

static int score_hist_bin(int score_stm) noexcept {
    if (score_stm <= -WIN_BOUND) return 0;
    if (score_stm < -2000) return 1;
    if (score_stm < -1000) return 2;
    if (score_stm < -500)  return 3;
    if (score_stm < -200)  return 4;
    if (score_stm < -50)   return 5;
    if (score_stm <= 50)   return 6;
    if (score_stm <= 200)  return 7;
    if (score_stm <= 500)  return 8;
    if (score_stm <= 1000) return 9;
    if (score_stm <= 2000) return 10;
    if (score_stm < WIN_BOUND) return 11;
    return 12;
}

static const char* SCORE_HIST_LABELS[SCORE_HIST_BINS] = {
    "<=-mate", "(-mate,-2000]", "(-2000,-1000]", "(-1000,-500]",
    "(-500,-200]", "(-200,-50]", "[-50,50]", "(50,200]",
    "(200,500]", "(500,1000]", "(1000,2000]", "(2000,mate)", ">=mate"
};

static uint8_t outcome_to_win_kind(const Outcome& oc) noexcept {
    if (oc.status == STATUS_WIN) {
        if (oc.category == 1) {
            if (oc.tier == 3) return RBIN_WIN_PROPER_EXCELL;
            if (oc.tier == 2) return RBIN_WIN_PROPER_MAJOR;
            return RBIN_WIN_PROPER_MAGNA;
        }
        if (oc.category == 2) {
            if (oc.tier == 1) return RBIN_WIN_DE_CORPORE;
            return RBIN_WIN_DE_BONIS;
        }
        if (oc.category == 3) return RBIN_WIN_STALEMATE;
        return RBIN_WIN_UNKNOWN;
    }
    if (oc.status == STATUS_DRAW) {
        if (oc.tier == 1) return RBIN_WIN_REPETITION;
        if (oc.tier == 2) return RBIN_WIN_QUIET_CLOCK;
    }
    return RBIN_WIN_UNKNOWN;
}

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t s) noexcept : state(s) {}
    uint64_t next() noexcept {
        state = splitmix64_step(state);
        return state;
    }
    uint32_t next_bounded(uint32_t n) noexcept {
        if (n <= 1) return 0;
        return static_cast<uint32_t>(next() % n);
    }
    double next_unit() noexcept {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SharedStats {
    std::mutex io_mu;
    std::ofstream ofs;
    bool io_error = false;

    std::atomic<uint64_t> games_done{0};
    std::atomic<uint64_t> records_saved{0};
    std::atomic<uint64_t> total_nodes{0};
    std::atomic<uint64_t> total_plies{0};
    std::atomic<uint64_t> wdl[3]{{0}, {0}, {0}};
    std::atomic<uint64_t> win_kinds[NUM_WIN_KINDS]{};
    std::atomic<uint64_t> score_hist[SCORE_HIST_BINS]{};
    std::atomic<uint64_t> flag_counts[8]{};
    std::atomic<uint64_t> opening_retries{0};
    std::atomic<uint64_t> errors{0};

    std::atomic<uint32_t> next_game_id{0};
    std::atomic<bool> stop_spawning{false};
};

static uint64_t position_dedup_key(const Position& pos) noexcept {
    uint64_t h = pos.st->hash;
    h ^= splitmix64_step(static_cast<uint64_t>(pos.st->cap_bodies[0])
                       | (static_cast<uint64_t>(pos.st->cap_bodies[1]) << 8)
                       | (static_cast<uint64_t>(pos.st->cap_value[0]) << 16)
                       | (static_cast<uint64_t>(pos.st->cap_value[1]) << 32));
    return h;
}

static DatagenRecord pack_record(const Position& pos, uint32_t game_id, uint16_t ply,
                                 int score_stm, Move best, bool in_rand_opening) noexcept {
    DatagenRecord rec{};
    rec.game_id = game_id;
    rec.ply = ply;
    rec.stm = static_cast<uint8_t>(pos.side_to_move);
    rec.outcome = RBIN_OUTCOME_DRAW;

    int clamped = std::clamp(score_stm, -SCORE_CLAMP_LIMIT, SCORE_CLAMP_LIMIT);
    rec.score_cp = static_cast<int16_t>(clamped);
    rec.win_kind = RBIN_WIN_UNKNOWN;

    uint8_t flags = 0;
    if (!best.is_none()) {
        if (best.action() == ACT_CAPTURE) {
            flags |= RBIN_POS_BEST_IS_CAP;
        } else if (best.action() == ACT_FLY) {
            flags |= RBIN_POS_BEST_IS_FLY;
        } else if (best.action() == ACT_MOVE && pos.has_move_capture(best.from_sq(), best.to_sq())) {
            flags |= RBIN_POS_BEST_IS_CAP;
        }
    }
    if (!find_immediate_proper_win(pos, pos.side_to_move).is_none()) {
        flags |= RBIN_POS_IMM_PROPER_WIN;
    }
    if (in_rand_opening) {
        flags |= RBIN_POS_IN_RANDOM_OPENING;
    }
    if (has_any_stationary_threat(pos, pos.side_to_move)) {
        flags |= RBIN_POS_STM_STAT_THREAT;
    }
    if (has_any_stationary_threat(pos, other_color(pos.side_to_move))) {
        flags |= RBIN_POS_OPP_STAT_THREAT;
    }
    if (std::abs(clamped) >= WIN_BOUND) {
        flags |= RBIN_POS_SCORE_IS_MATE;
    }
    if (pos.piece_sq[WHITE_PYR_PID] < 0 || pos.piece_mask[WHITE_PYR_PID] != 0x3Fu
        || pos.piece_sq[BLACK_PYR_PID] < 0 || pos.piece_mask[BLACK_PYR_PID] != 0x1Fu) {
        flags |= RBIN_POS_PYR_DAMAGED;
    }
    rec.pos_flags = flags;

    for (int pid = 0; pid < NUM_PIECES; ++pid) {
        int s = pos.piece_sq[pid];
        rec.sq[pid] = (s >= 0 && s < NUM_SQUARES) ? static_cast<uint8_t>(s) : 255u;
    }
    rec.w_pyr_mask = (pos.piece_sq[WHITE_PYR_PID] >= 0) ? pos.piece_mask[WHITE_PYR_PID] : 0u;
    rec.b_pyr_mask = (pos.piece_sq[BLACK_PYR_PID] >= 0) ? pos.piece_mask[BLACK_PYR_PID] : 0u;
    rec.cap_bodies[0] = pos.st->cap_bodies[0];
    rec.cap_bodies[1] = pos.st->cap_bodies[1];
    rec.cap_value[0] = pos.st->cap_value[0];
    rec.cap_value[1] = pos.st->cap_value[1];
    int qc = std::clamp<int>(pos.st->no_capture_plies, 0, 255);
    rec.quiet_clock = static_cast<uint8_t>(qc);
    rec.cap_digits[0] = static_cast<uint8_t>(std::min<int>(pos.st->cap_digits[0], 255));
    rec.cap_digits[1] = static_cast<uint8_t>(std::min<int>(pos.st->cap_digits[1], 255));
    rec.pad = 0;
    return rec;
}

static bool flush_batch(SharedStats& shared, std::vector<DatagenRecord>& batch) {
    if (batch.empty()) return true;
    std::lock_guard<std::mutex> lock(shared.io_mu);
    if (shared.io_error) return false;
    const char* ptr = reinterpret_cast<const char*>(batch.data());
    std::streamsize bytes = static_cast<std::streamsize>(batch.size() * sizeof(DatagenRecord));
    shared.ofs.write(ptr, bytes);
    if (!shared.ofs) {
        shared.io_error = true;
        shared.stop_spawning.store(true, std::memory_order_relaxed);
        return false;
    }
    batch.clear();
    return true;
}

static void print_usage() {
    std::cerr << "Usage: asilo --datagen --out <path> [options]\n"
              << "  --games <N>                Total games to play (0 = use --positions)\n"
              << "  --positions <M>            Stop spawning after >= M saved positions\n"
              << "  --nodes <K>                Search nodes per move (default 4000)\n"
              << "  --depth <D>                Max search depth cap (default 20)\n"
              << "  --threads <T>              Worker threads 1..64 (default 8)\n"
              << "  --random-plies <lo-hi>     Random legal opening plies (default 6-10)\n"
              << "  --even-rand-plies          Sample only even random opening ply counts (White moves first)\n"
              << "  --use-threat-ext 0|1       Enable UseThreatExt during datagen search (default 0)\n"
              << "  --endgame-frac <p>         Fraction of synthetic stripped-endgame starts (default 0.0)\n"
              << "  --endgame-pieces <lo-hi>   Pieces on board for stripped endgames (default 6-26)\n"
              << "  --random-eps <p>           Extra random-move prob per ply, unsaved (default 0.0)\n"
              << "  --seed <S>                 64-bit decimal or 0x hex seed\n"
              << "  --eval-mode <mode>         classical|classical_orig|classical_tuned|nnue|material\n"
              << "  --eval-file <path>         NNUE .rnnue weights file (required for nnue)\n"
              << "  --eval-params <path>       Classical EvalParams override file\n"
              << "  --eval-tag <u32>           Override header eval_tag\n"
              << "  --hash <MB>                Per-thread TT MB (default 8)\n"
              << "  --adjudicate-score <cp>    Win adjudication score, 0=off (default 3500)\n"
              << "  --adjudicate-plies <p>     Consecutive plies >= score (default 10)\n"
              << "  --adj-mate-plies <p>       Consecutive mate plies, 0=off (default 2)\n"
              << "  --draw-adj-score <cp>      Draw adjudication score, 0=off (default 25)\n"
              << "  --draw-adj-plies <p>       Consecutive near-0 plies (default 16)\n"
              << "  --draw-adj-min-ply <p>     Min ply for draw adj (default 100)\n"
              << "  --keep-captures 0|1        Save capture-best positions (default 1)\n"
              << "  --filter-mates 0|1         Drop mate-scored positions (default 0)\n"
              << "  --dedup-game 0|1           Skip duplicate positions within game (default 1)\n"
              << "  --max-plies <P>            Max plies per game (default 300)\n"
              << "  --min-ply-save <k>         Min game ply to save (default 0)\n"
              << "  --log-interval <sec>       Progress log period (default 5.0)\n"
              << "  --no-manifest              Skip writing <out>.json manifest\n";
}

static bool parse_cli(int argc, char** argv, DatagenOptions& opts, RbinEvalMode& rbin_mode, SearchConfig& base_cfg) {
    {
        std::ostringstream cs;
        for (int i = 0; i < argc; ++i) {
            if (i > 0) cs << ' ';
            cs << argv[i];
        }
        opts.cmd_line = cs.str();
    }

    auto need_val = [&](int& i, const std::string& flag) -> const char* {
        if (i + 1 >= argc) {
            std::cerr << "error missing_value " << flag << std::endl;
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage();
            return false;
        } else if (a == "--out") {
            const char* v = need_val(i, a); if (!v) return false;
            opts.out_path = v;
        } else if (a == "--games") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_u64_arg(v, opts.games)) { std::cerr << "error invalid_games " << v << std::endl; return false; }
        } else if (a == "--positions") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_u64_arg(v, opts.target_positions)) { std::cerr << "error invalid_positions " << v << std::endl; return false; }
        } else if (a == "--nodes") {
            const char* v = need_val(i, a); if (!v) return false;
            uint64_t tmp = 0;
            if (!parse_u64_arg(v, tmp) || tmp == 0 || tmp > std::numeric_limits<uint32_t>::max()) {
                std::cerr << "error invalid_nodes " << v << std::endl; return false;
            }
            opts.nodes = static_cast<uint32_t>(tmp);
        } else if (a == "--depth") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 1 || tmp > MAX_PLY - 4) {
                std::cerr << "error invalid_depth " << v << std::endl; return false;
            }
            opts.max_depth = static_cast<int>(tmp);
        } else if (a == "--threads") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 1 || tmp > 64) {
                std::cerr << "error invalid_threads " << v << std::endl; return false;
            }
            opts.threads = static_cast<int>(tmp);
        } else if (a == "--random-plies") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_range_u16(v, opts.rand_plies_min, opts.rand_plies_max)) {
                std::cerr << "error invalid_random_plies " << v << std::endl; return false;
            }
        } else if (a == "--even-rand-plies") {
            opts.even_rand_plies = true;
        } else if (a == "--use-threat-ext") {
            const char* v = need_val(i, a); if (!v) return false;
            if (std::string(v) != "0" && std::string(v) != "1") {
                std::cerr << "error invalid_use_threat_ext " << v << std::endl; return false;
            }
            opts.use_threat_ext = (v[0] == '1');
        } else if (a == "--endgame-frac") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_double_arg(v, opts.endgame_frac) || opts.endgame_frac < 0.0 || opts.endgame_frac > 1.0) {
                std::cerr << "error invalid_endgame_frac " << v << std::endl; return false;
            }
        } else if (a == "--endgame-pieces") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_range_u16(v, opts.endgame_pieces_min, opts.endgame_pieces_max)
                || opts.endgame_pieces_min < 4 || opts.endgame_pieces_max > NUM_PIECES) {
                std::cerr << "error invalid_endgame_pieces " << v << std::endl; return false;
            }
        } else if (a == "--random-eps") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_double_arg(v, opts.random_eps) || opts.random_eps < 0.0 || opts.random_eps > 0.5) {
                std::cerr << "error invalid_random_eps " << v << std::endl; return false;
            }
        } else if (a == "--seed") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_u64_arg(v, opts.seed)) { std::cerr << "error invalid_seed " << v << std::endl; return false; }
        } else if (a == "--eval-mode") {
            const char* v = need_val(i, a); if (!v) return false;
            opts.eval_mode_str = v;
        } else if (a == "--eval-file") {
            const char* v = need_val(i, a); if (!v) return false;
            opts.eval_file = v;
        } else if (a == "--eval-params") {
            const char* v = need_val(i, a); if (!v) return false;
            opts.eval_params_file = v;
        } else if (a == "--eval-tag") {
            const char* v = need_val(i, a); if (!v) return false;
            uint64_t tmp = 0;
            if (!parse_u64_arg(v, tmp) || tmp > std::numeric_limits<uint32_t>::max()) {
                std::cerr << "error invalid_eval_tag " << v << std::endl; return false;
            }
            opts.eval_tag = static_cast<uint32_t>(tmp);
            opts.eval_tag_override = true;
        } else if (a == "--hash") {
            const char* v = need_val(i, a); if (!v) return false;
            uint64_t tmp = 0;
            if (!parse_u64_arg(v, tmp) || tmp < 1 || tmp > 1024) {
                std::cerr << "error invalid_hash_mb " << v << std::endl; return false;
            }
            opts.hash_mb = static_cast<size_t>(tmp);
        } else if (a == "--adjudicate-score") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 0 || tmp > SCORE_CLAMP_LIMIT) {
                std::cerr << "error invalid_adjudicate_score " << v << std::endl; return false;
            }
            opts.adj_win_score = static_cast<int>(tmp);
        } else if (a == "--adjudicate-plies") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 1 || tmp > 200) {
                std::cerr << "error invalid_adjudicate_plies " << v << std::endl; return false;
            }
            opts.adj_win_plies = static_cast<int>(tmp);
        } else if (a == "--adj-mate-plies") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 0 || tmp > 50) {
                std::cerr << "error invalid_adj_mate_plies " << v << std::endl; return false;
            }
            opts.adj_mate_plies = static_cast<int>(tmp);
        } else if (a == "--draw-adj-score") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 0 || tmp > 5000) {
                std::cerr << "error invalid_draw_adj_score " << v << std::endl; return false;
            }
            opts.adj_draw_score = static_cast<int>(tmp);
        } else if (a == "--draw-adj-plies") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 1 || tmp > 200) {
                std::cerr << "error invalid_draw_adj_plies " << v << std::endl; return false;
            }
            opts.adj_draw_plies = static_cast<int>(tmp);
        } else if (a == "--draw-adj-min-ply") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 0 || tmp > 2000) {
                std::cerr << "error invalid_draw_adj_min_ply " << v << std::endl; return false;
            }
            opts.adj_draw_min_ply = static_cast<int>(tmp);
        } else if (a == "--keep-captures") {
            const char* v = need_val(i, a); if (!v) return false;
            if (std::string(v) != "0" && std::string(v) != "1") {
                std::cerr << "error invalid_keep_captures " << v << std::endl; return false;
            }
            opts.keep_captures = (v[0] == '1');
        } else if (a == "--filter-mates") {
            const char* v = need_val(i, a); if (!v) return false;
            if (std::string(v) != "0" && std::string(v) != "1") {
                std::cerr << "error invalid_filter_mates " << v << std::endl; return false;
            }
            opts.filter_mates = (v[0] == '1');
        } else if (a == "--dedup-game") {
            const char* v = need_val(i, a); if (!v) return false;
            if (std::string(v) != "0" && std::string(v) != "1") {
                std::cerr << "error invalid_dedup_game " << v << std::endl; return false;
            }
            opts.dedup_game = (v[0] == '1');
        } else if (a == "--max-plies") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 10 || tmp > 2000) {
                std::cerr << "error invalid_max_plies " << v << std::endl; return false;
            }
            opts.max_plies = static_cast<int>(tmp);
        } else if (a == "--min-ply-save") {
            const char* v = need_val(i, a); if (!v) return false;
            int64_t tmp = 0;
            if (!parse_i64_arg(v, tmp) || tmp < 0 || tmp > 1000) {
                std::cerr << "error invalid_min_ply_save " << v << std::endl; return false;
            }
            opts.min_ply_save = static_cast<int>(tmp);
        } else if (a == "--log-interval") {
            const char* v = need_val(i, a); if (!v) return false;
            if (!parse_double_arg(v, opts.log_interval_s) || opts.log_interval_s < 0.2 || opts.log_interval_s > 600.0) {
                std::cerr << "error invalid_log_interval " << v << std::endl; return false;
            }
        } else if (a == "--no-manifest") {
            opts.write_manifest = false;
        } else {
            std::cerr << "error unknown_arg " << a << std::endl;
            return false;
        }
    }

    if (opts.out_path.empty()) {
        std::cerr << "error missing_out_path" << std::endl;
        return false;
    }
    if (opts.games == 0 && opts.target_positions == 0) {
        opts.games = 1000;
    }
    if (opts.rand_plies_max >= static_cast<uint16_t>(opts.max_plies)) {
        std::cerr << "error random_plies_exceeds_max_plies" << std::endl;
        return false;
    }

    base_cfg = SearchConfig::preset_full();
    base_cfg.hash_mb = opts.hash_mb;

    if (opts.eval_mode_str == "classical_orig" || opts.eval_mode_str == "orig") {
        base_cfg = SearchConfig::preset_classical_orig();
        base_cfg.hash_mb = opts.hash_mb;
        rbin_mode = RBIN_EVAL_CLASSICAL_ORIG;
    } else if (opts.eval_mode_str == "classical" || opts.eval_mode_str == "classical_tuned" || opts.eval_mode_str == "full") {
        base_cfg = SearchConfig::preset_full();
        base_cfg.hash_mb = opts.hash_mb;
        rbin_mode = RBIN_EVAL_CLASSICAL_TUNED;
    } else if (opts.eval_mode_str == "material") {
        base_cfg = SearchConfig::preset_full();
        base_cfg.eval_mode = EVAL_MATERIAL_ONLY;
        base_cfg.hash_mb = opts.hash_mb;
        rbin_mode = RBIN_EVAL_OTHER;
    } else if (opts.eval_mode_str == "nnue") {
#ifdef RITH_HAS_NNUE
        if (opts.eval_file.empty()) {
            std::cerr << "error missing_eval_file_for_nnue" << std::endl;
            return false;
        }
        base_cfg = SearchConfig::preset_nnue();
        base_cfg.hash_mb = opts.hash_mb;
        rbin_mode = RBIN_EVAL_NNUE;
        // Validate NNUE file upfront before spawning worker threads
        {
            Engine probe;
            std::string err;
            if (!probe.load_nnue(opts.eval_file, err)) {
                std::cerr << "error invalid_eval_file " << err << std::endl;
                return false;
            }
        }
#else
        std::cerr << "error nnue_not_compiled" << std::endl;
        return false;
#endif
    } else {
        std::cerr << "error unknown_eval_mode " << opts.eval_mode_str << std::endl;
        return false;
    }

    if (!opts.eval_params_file.empty()) {
        std::string err;
        if (!load_eval_params_file(opts.eval_params_file, base_cfg.eval_params, err)) {
            std::cerr << "error invalid_eval_params " << err << std::endl;
            return false;
        }
        base_cfg.eval_mode = EVAL_CLASSICAL;
        rbin_mode = RBIN_EVAL_CLASSICAL_TUNED;
    }

    if (!opts.eval_tag_override) {
        std::string tag_src = opts.eval_mode_str + "|" + opts.eval_file + "|" + dump_eval_params(base_cfg.eval_params);
        opts.eval_tag = fnv1a_32(tag_src);
    }
    base_cfg.use_threat_ext = opts.use_threat_ext;
    if (opts.even_rand_plies) {
        uint16_t lo_e = (opts.rand_plies_min & 1u) ? static_cast<uint16_t>(opts.rand_plies_min + 1u) : opts.rand_plies_min;
        uint16_t hi_e = (opts.rand_plies_max & 1u) ? static_cast<uint16_t>(opts.rand_plies_max - 1u) : opts.rand_plies_max;
        if (lo_e > hi_e) {
            std::cerr << "error no_even_ply_in_range" << std::endl;
            return false;
        }
    }
    return true;
}

static void worker_loop(const DatagenOptions& opts, const SearchConfig& base_cfg, SharedStats& shared) {
    Engine engine;
    if (base_cfg.eval_mode == EVAL_NNUE && !opts.eval_file.empty()) {
        std::string err;
        if (!engine.load_nnue(opts.eval_file, err)) {
            shared.errors.fetch_add(1, std::memory_order_relaxed);
            shared.stop_spawning.store(true, std::memory_order_relaxed);
            return;
        }
    }
    engine.apply_config(base_cfg);

    std::vector<StateInfo> st_pool(static_cast<size_t>(opts.max_plies) + 64);
    std::vector<DatagenRecord> game_recs;
    game_recs.reserve(static_cast<size_t>(opts.max_plies));
    std::vector<DatagenRecord> out_batch;
    out_batch.reserve(4096);
    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(512);
    Move legal[MAX_MOVES];

    while (!shared.stop_spawning.load(std::memory_order_relaxed)) {
        if (opts.target_positions > 0
            && shared.records_saved.load(std::memory_order_relaxed) >= opts.target_positions) {
            shared.stop_spawning.store(true, std::memory_order_relaxed);
            break;
        }

        uint32_t game_id = shared.next_game_id.fetch_add(1, std::memory_order_relaxed);
        if (opts.games > 0 && static_cast<uint64_t>(game_id) >= opts.games) {
            break;
        }

        // Deterministic per-game opening + exploration RNG
        Position pos;
        int cur_ply = 0;
        bool opening_ok = false;
        uint64_t game_seed_base = opts.seed ^ (static_cast<uint64_t>(game_id + 1u) * 0x9E3779B97F4A7C15ULL);
        Rng64 game_rng(game_seed_base);

        bool is_endgame_seed = (opts.endgame_frac > 0.0 && game_rng.next_unit() < opts.endgame_frac);
        for (int attempt = 0; attempt < 32; ++attempt) {
            if (attempt > 0) {
                game_rng = Rng64(game_seed_base ^ (static_cast<uint64_t>(attempt) * 0xBF58476D1CE4E5B9ULL));
                shared.opening_retries.fetch_add(1, std::memory_order_relaxed);
            }
            if (is_endgame_seed) {
                int stm_init = static_cast<int>(game_rng.next_bounded(2u));
                pos.set_empty(st_pool[0], stm_init);
                uint32_t pspan = static_cast<uint32_t>(opts.endgame_pieces_max - opts.endgame_pieces_min + 1u);
                int target_n = static_cast<int>(opts.endgame_pieces_min + game_rng.next_bounded(pspan));
                int w_cnt = std::clamp(static_cast<int>(2u + game_rng.next_bounded(static_cast<uint32_t>(std::max(1, target_n - 3)))), 2, std::min(24, target_n - 2));
                int b_cnt = std::clamp(target_n - w_cnt, 2, 24);
                int wpids[24], bpids[24], sqs[NUM_SQUARES];
                for (int i = 0; i < 24; ++i) { wpids[i] = i; bpids[i] = 24 + i; }
                for (int i = 0; i < NUM_SQUARES; ++i) sqs[i] = i;
                for (int i = 23; i > 0; --i) {
                    int j = static_cast<int>(game_rng.next_bounded(static_cast<uint32_t>(i + 1)));
                    std::swap(wpids[i], wpids[j]);
                    j = static_cast<int>(game_rng.next_bounded(static_cast<uint32_t>(i + 1)));
                    std::swap(bpids[i], bpids[j]);
                }
                for (int i = NUM_SQUARES - 1; i > 0; --i) {
                    int j = static_cast<int>(game_rng.next_bounded(static_cast<uint32_t>(i + 1)));
                    std::swap(sqs[i], sqs[j]);
                }
                int sp_idx = 0;
                for (int i = 0; i < w_cnt; ++i) {
                    int pid = wpids[i];
                    uint8_t pm = 0;
                    if (PIECE_SPECS[pid].shape == SHAPE_PYRAMID) {
                        uint8_t fm = PIECE_SPECS[pid].full_mask;
                        pm = (game_rng.next_bounded(2u) == 0) ? fm : static_cast<uint8_t>(1u + game_rng.next_bounded(fm));
                    }
                    pos.place_piece(sqs[sp_idx++], pid, pm);
                }
                for (int i = 0; i < b_cnt; ++i) {
                    int pid = bpids[i];
                    uint8_t pm = 0;
                    if (PIECE_SPECS[pid].shape == SHAPE_PYRAMID) {
                        uint8_t fm = PIECE_SPECS[pid].full_mask;
                        pm = (game_rng.next_bounded(2u) == 0) ? fm : static_cast<uint8_t>(1u + game_rng.next_bounded(fm));
                    }
                    pos.place_piece(sqs[sp_idx++], pid, pm);
                }
                int wb = static_cast<int>(game_rng.next_bounded(8u));
                int bb = static_cast<int>(game_rng.next_bounded(8u));
                int wv = static_cast<int>(game_rng.next_bounded(460u));
                int bv = static_cast<int>(game_rng.next_bounded(460u));
                pos.finalize_setup(st_pool[0], stm_init, wb, wv, 0, bb, bv, 0, 0);
                cur_ply = 0;
                if (pos.st->outcome.status == STATUS_ONGOING) {
                    opening_ok = true;
                    break;
                }
                continue;
            }
            pos.set_startpos(st_pool[0]);
            cur_ply = 0;
            int target_rand = 0;
            if (opts.even_rand_plies) {
                uint16_t lo_e = (opts.rand_plies_min & 1u) ? static_cast<uint16_t>(opts.rand_plies_min + 1u) : opts.rand_plies_min;
                uint16_t hi_e = (opts.rand_plies_max & 1u) ? static_cast<uint16_t>(opts.rand_plies_max - 1u) : opts.rand_plies_max;
                uint32_t neven = static_cast<uint32_t>((hi_e - lo_e) / 2u + 1u);
                target_rand = static_cast<int>(lo_e + 2u * game_rng.next_bounded(neven));
            } else {
                uint32_t span = static_cast<uint32_t>(opts.rand_plies_max - opts.rand_plies_min + 1u);
                target_rand = static_cast<int>(opts.rand_plies_min + game_rng.next_bounded(span));
            }
            bool terminated_early = false;
            for (int r = 0; r < target_rand; ++r) {
                int nl = generate_all_moves(pos, legal);
                if (nl <= 0) {
                    terminated_early = true;
                    break;
                }
                Move rm = legal[game_rng.next_bounded(static_cast<uint32_t>(nl))];
                pos.make_move(rm, st_pool[static_cast<size_t>(cur_ply + 1)]);
                ++cur_ply;
                if (pos.st->outcome.status != STATUS_ONGOING) {
                    terminated_early = true;
                    break;
                }
            }
            if (!terminated_early && pos.st->outcome.status == STATUS_ONGOING) {
                opening_ok = true;
                break;
            }
        }
        if (!opening_ok) {
            shared.errors.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        engine.new_game();
        game_recs.clear();
        seen_keys.clear();

        int adj_w_pos = 0, adj_w_neg = 0;
        int adj_m_pos = 0, adj_m_neg = 0;
        int adj_draw = 0;
        uint8_t final_outcome = RBIN_OUTCOME_DRAW;
        uint8_t final_win_kind = RBIN_WIN_MAX_PLIES_DRAW;
        uint64_t game_nodes = 0;
        uint64_t game_search_plies = 0;
        bool game_aborted = false;

        while (cur_ply < opts.max_plies) {
            if (pos.st->outcome.status != STATUS_ONGOING) {
                if (pos.st->outcome.status == STATUS_WIN) {
                    final_outcome = (pos.st->outcome.winner == WHITE)
                        ? RBIN_OUTCOME_WHITE_WIN : RBIN_OUTCOME_BLACK_WIN;
                } else {
                    final_outcome = RBIN_OUTCOME_DRAW;
                }
                final_win_kind = outcome_to_win_kind(pos.st->outcome);
                break;
            }

            // Optional unsaved random perturbation for extra diversity
            if (opts.random_eps > 0.0 && game_rng.next_unit() < opts.random_eps) {
                int nl = generate_all_moves(pos, legal);
                if (nl <= 0) {
                    final_outcome = (pos.side_to_move == WHITE)
                        ? RBIN_OUTCOME_BLACK_WIN : RBIN_OUTCOME_WHITE_WIN;
                    final_win_kind = RBIN_WIN_STALEMATE;
                    break;
                }
                Move rm = legal[game_rng.next_bounded(static_cast<uint32_t>(nl))];
                pos.make_move(rm, st_pool[static_cast<size_t>(cur_ply + 1)]);
                ++cur_ply;
                adj_w_pos = adj_w_neg = adj_m_pos = adj_m_neg = adj_draw = 0;
                continue;
            }

            SearchLimits lim;
            lim.max_depth = opts.max_depth;
            lim.max_nodes = static_cast<int64_t>(opts.nodes);
            lim.movetime_ms = 0;
            lim.silent = true;

            SearchResult res = engine.search(pos, lim);
            game_nodes += res.nodes;
            ++game_search_plies;

            if (res.best_move.is_none() || !is_pseudo_move_legal(pos, res.best_move)) {
                shared.errors.fetch_add(1, std::memory_order_relaxed);
                game_aborted = true;
                break;
            }

            int score_stm = std::clamp(res.score, -SCORE_CLAMP_LIMIT, SCORE_CLAMP_LIMIT);
            int score_white = (pos.side_to_move == WHITE) ? score_stm : -score_stm;

            bool save = (cur_ply >= opts.min_ply_save);
            DatagenRecord rec{};
            if (save) {
                uint64_t dk = position_dedup_key(pos);
                if (opts.dedup_game && !seen_keys.insert(dk).second) {
                    save = false;
                } else {
                    rec = pack_record(pos, game_id, static_cast<uint16_t>(cur_ply),
                                      score_stm, res.best_move, false);
                    if (!opts.keep_captures && (rec.pos_flags & RBIN_POS_BEST_IS_CAP)) save = false;
                    if (opts.filter_mates && (rec.pos_flags & RBIN_POS_SCORE_IS_MATE)) save = false;
                }
            }
            if (save) {
                game_recs.push_back(rec);
            }

            // Adjudication checks (tracked in absolute White POV)
            if (opts.adj_mate_plies > 0) {
                if (score_white >= WIN_BOUND) { ++adj_m_pos; adj_m_neg = 0; }
                else if (score_white <= -WIN_BOUND) { ++adj_m_neg; adj_m_pos = 0; }
                else { adj_m_pos = adj_m_neg = 0; }
                if (adj_m_pos >= opts.adj_mate_plies) {
                    final_outcome = RBIN_OUTCOME_WHITE_WIN;
                    final_win_kind = RBIN_WIN_ADJUDICATED_WIN;
                    break;
                }
                if (adj_m_neg >= opts.adj_mate_plies) {
                    final_outcome = RBIN_OUTCOME_BLACK_WIN;
                    final_win_kind = RBIN_WIN_ADJUDICATED_WIN;
                    break;
                }
            }
            if (opts.adj_win_score > 0) {
                if (score_white >= opts.adj_win_score) { ++adj_w_pos; adj_w_neg = 0; }
                else if (score_white <= -opts.adj_win_score) { ++adj_w_neg; adj_w_pos = 0; }
                else { adj_w_pos = adj_w_neg = 0; }
                if (adj_w_pos >= opts.adj_win_plies) {
                    final_outcome = RBIN_OUTCOME_WHITE_WIN;
                    final_win_kind = RBIN_WIN_ADJUDICATED_WIN;
                    break;
                }
                if (adj_w_neg >= opts.adj_win_plies) {
                    final_outcome = RBIN_OUTCOME_BLACK_WIN;
                    final_win_kind = RBIN_WIN_ADJUDICATED_WIN;
                    break;
                }
            }
            if (opts.adj_draw_score > 0 && cur_ply >= opts.adj_draw_min_ply) {
                if (std::abs(score_white) <= opts.adj_draw_score) ++adj_draw;
                else adj_draw = 0;
                if (adj_draw >= opts.adj_draw_plies) {
                    final_outcome = RBIN_OUTCOME_DRAW;
                    final_win_kind = RBIN_WIN_ADJUDICATED_DRAW;
                    break;
                }
            }

            pos.make_move(res.best_move, st_pool[static_cast<size_t>(cur_ply + 1)]);
            ++cur_ply;
        }

        if (game_aborted) continue;

        // Re-check terminal status if we hit max_plies right after the last move
        if (cur_ply >= opts.max_plies && pos.st->outcome.status != STATUS_ONGOING) {
            if (pos.st->outcome.status == STATUS_WIN) {
                final_outcome = (pos.st->outcome.winner == WHITE)
                    ? RBIN_OUTCOME_WHITE_WIN : RBIN_OUTCOME_BLACK_WIN;
            } else {
                final_outcome = RBIN_OUTCOME_DRAW;
            }
            final_win_kind = outcome_to_win_kind(pos.st->outcome);
        }

        uint64_t local_hist[SCORE_HIST_BINS]{};
        uint64_t local_flags[8]{};
        for (auto& rec : game_recs) {
            rec.outcome = final_outcome;
            rec.win_kind = final_win_kind;
            ++local_hist[score_hist_bin(rec.score_cp)];
            for (int b = 0; b < 8; ++b) {
                if ((rec.pos_flags >> b) & 1u) ++local_flags[b];
            }
        }

        out_batch.insert(out_batch.end(), game_recs.begin(), game_recs.end());
        if (out_batch.size() >= 2048) {
            if (!flush_batch(shared, out_batch)) break;
        }

        shared.games_done.fetch_add(1, std::memory_order_relaxed);
        shared.records_saved.fetch_add(static_cast<uint64_t>(game_recs.size()), std::memory_order_relaxed);
        shared.total_nodes.fetch_add(game_nodes, std::memory_order_relaxed);
        shared.total_plies.fetch_add(game_search_plies, std::memory_order_relaxed);
        shared.wdl[final_outcome].fetch_add(1, std::memory_order_relaxed);
        shared.win_kinds[final_win_kind < NUM_WIN_KINDS ? final_win_kind : 0].fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < SCORE_HIST_BINS; ++i) {
            if (local_hist[i]) shared.score_hist[i].fetch_add(local_hist[i], std::memory_order_relaxed);
        }
        for (int b = 0; b < 8; ++b) {
            if (local_flags[b]) shared.flag_counts[b].fetch_add(local_flags[b], std::memory_order_relaxed);
        }
    }

    flush_batch(shared, out_batch);
}

static bool write_manifest(const DatagenOptions& opts, const DatagenHeader& hdr,
                           const SharedStats& shared, double elapsed_s,
                           const std::string& sha256) {
    std::string mpath = opts.out_path + ".json";
    std::ofstream mf(mpath, std::ios::binary | std::ios::trunc);
    if (!mf) {
        std::cerr << "error cannot_write_manifest " << mpath << std::endl;
        return false;
    }

    uint64_t recs = hdr.num_records;
    uint64_t games = hdr.num_games;
    uint64_t nodes = shared.total_nodes.load();
    uint64_t w_black = shared.wdl[RBIN_OUTCOME_BLACK_WIN].load();
    uint64_t w_draw  = shared.wdl[RBIN_OUTCOME_DRAW].load();
    uint64_t w_white = shared.wdl[RBIN_OUTCOME_WHITE_WIN].load();
    double pos_s = elapsed_s > 0.0 ? static_cast<double>(recs) / elapsed_s : 0.0;
    double games_s = elapsed_s > 0.0 ? static_cast<double>(games) / elapsed_s : 0.0;
    double avg_nps = elapsed_s > 0.0 ? static_cast<double>(nodes) / elapsed_s : 0.0;

    mf << std::fixed << std::setprecision(3);
    mf << "{\n";
    mf << "  \"format\": \"rbin_v1\",\n";
    mf << "  \"engine\": \"Asilo 3.5\",\n";
    mf << "  \"file\": \"" << json_escape(opts.out_path) << "\",\n";
    mf << "  \"sha256\": \"" << sha256 << "\",\n";
    mf << "  \"header_bytes\": " << sizeof(DatagenHeader) << ",\n";
    mf << "  \"record_bytes\": " << sizeof(DatagenRecord) << ",\n";
    mf << "  \"header_flags\": " << hdr.flags << ",\n";
    mf << "  \"score_pov\": \"stm\",\n";
    mf << "  \"outcome_encoding\": \"0=black_win,1=draw,2=white_win\",\n";
    mf << "  \"eval_mode\": \"" << json_escape(opts.eval_mode_str) << "\",\n";
    mf << "  \"eval_tag\": " << hdr.eval_tag << ",\n";
    mf << "  \"eval_file\": \"" << json_escape(opts.eval_file) << "\",\n";
    mf << "  \"eval_params_file\": \"" << json_escape(opts.eval_params_file) << "\",\n";
    mf << "  \"command\": \"" << json_escape(opts.cmd_line) << "\",\n";
    mf << "  \"timestamp_utc\": \"" << utc_timestamp_iso8601() << "\",\n";
    mf << "  \"seed\": " << opts.seed << ",\n";
    mf << "  \"threads\": " << opts.threads << ",\n";
    mf << "  \"hash_mb_per_thread\": " << opts.hash_mb << ",\n";
    mf << "  \"nodes_per_move\": " << opts.nodes << ",\n";
    mf << "  \"max_depth\": " << opts.max_depth << ",\n";
    mf << "  \"random_plies\": [" << opts.rand_plies_min << ", " << opts.rand_plies_max << "],\n";
    mf << "  \"even_rand_plies\": " << (opts.even_rand_plies ? "true" : "false") << ",\n";
    mf << "  \"use_threat_ext\": " << (opts.use_threat_ext ? "true" : "false") << ",\n";
    mf << "  \"endgame_frac\": " << opts.endgame_frac << ",\n";
    mf << "  \"endgame_pieces\": [" << opts.endgame_pieces_min << ", " << opts.endgame_pieces_max << "],\n";
    mf << "  \"random_eps\": " << opts.random_eps << ",\n";
    mf << "  \"adjudication\": {\n";
    mf << "    \"win_score\": " << opts.adj_win_score << ",\n";
    mf << "    \"win_plies\": " << opts.adj_win_plies << ",\n";
    mf << "    \"mate_plies\": " << opts.adj_mate_plies << ",\n";
    mf << "    \"draw_score\": " << opts.adj_draw_score << ",\n";
    mf << "    \"draw_plies\": " << opts.adj_draw_plies << ",\n";
    mf << "    \"draw_min_ply\": " << opts.adj_draw_min_ply << ",\n";
    mf << "    \"max_plies\": " << opts.max_plies << "\n";
    mf << "  },\n";
    mf << "  \"filters\": {\n";
    mf << "    \"keep_captures\": " << (opts.keep_captures ? "true" : "false") << ",\n";
    mf << "    \"filter_mates\": " << (opts.filter_mates ? "true" : "false") << ",\n";
    mf << "    \"dedup_game\": " << (opts.dedup_game ? "true" : "false") << ",\n";
    mf << "    \"min_ply_save\": " << opts.min_ply_save << "\n";
    mf << "  },\n";
    mf << "  \"num_games\": " << games << ",\n";
    mf << "  \"num_records\": " << recs << ",\n";
    mf << "  \"total_search_plies\": " << shared.total_plies.load() << ",\n";
    mf << "  \"total_nodes\": " << nodes << ",\n";
    mf << "  \"opening_retries\": " << shared.opening_retries.load() << ",\n";
    mf << "  \"errors\": " << shared.errors.load() << ",\n";
    mf << "  \"elapsed_seconds\": " << elapsed_s << ",\n";
    mf << "  \"positions_per_second\": " << pos_s << ",\n";
    mf << "  \"games_per_second\": " << games_s << ",\n";
    mf << "  \"avg_nps\": " << avg_nps << ",\n";
    mf << "  \"avg_records_per_game\": " << (games > 0 ? static_cast<double>(recs) / static_cast<double>(games) : 0.0) << ",\n";
    mf << "  \"wdl_games\": {\n";
    mf << "    \"white_win\": " << w_white << ",\n";
    mf << "    \"draw\": " << w_draw << ",\n";
    mf << "    \"black_win\": " << w_black << "\n";
    mf << "  },\n";
    mf << "  \"win_kind_games\": {\n";
    for (int k = 0; k < NUM_WIN_KINDS; ++k) {
        mf << "    \"" << win_kind_name(k) << "\": " << shared.win_kinds[k].load()
           << (k + 1 < NUM_WIN_KINDS ? ",\n" : "\n");
    }
    mf << "  },\n";
    mf << "  \"pos_flag_counts\": {\n";
    static constexpr const char* FLAG_NAMES[8] = {
        "best_is_cap", "best_is_fly", "imm_proper_win", "in_random_opening",
        "stm_stat_threat", "opp_stat_threat", "score_is_mate", "pyr_damaged"
    };
    for (int b = 0; b < 8; ++b) {
        mf << "    \"" << FLAG_NAMES[b] << "\": " << shared.flag_counts[b].load()
           << (b + 1 < 8 ? ",\n" : "\n");
    }
    mf << "  },\n";
    mf << "  \"score_histogram_stm\": {\n";
    for (int i = 0; i < SCORE_HIST_BINS; ++i) {
        mf << "    \"" << SCORE_HIST_LABELS[i] << "\": " << shared.score_hist[i].load()
           << (i + 1 < SCORE_HIST_BINS ? ",\n" : "\n");
    }
    mf << "  }\n";
    mf << "}\n";
    mf.flush();
    return static_cast<bool>(mf);
}

} // namespace

int run_datagen(int argc, char** argv) {
    DatagenOptions opts;
    RbinEvalMode rbin_mode = RBIN_EVAL_CLASSICAL_TUNED;
    SearchConfig base_cfg;
    if (!parse_cli(argc, argv, opts, rbin_mode, base_cfg)) {
        return 1;
    }

    SharedStats shared;
    shared.ofs.open(opts.out_path, std::ios::binary | std::ios::trunc);
    if (!shared.ofs) {
        std::cerr << "error cannot_open_out " << opts.out_path << std::endl;
        return 1;
    }

    DatagenHeader hdr{};
    std::memcpy(hdr.magic, RBIN_MAGIC, 4);
    hdr.version = RBIN_VERSION;
    hdr.record_size = static_cast<uint32_t>(sizeof(DatagenRecord));
    hdr.flags = RBIN_HDR_SCORE_STM_POV
              | ((static_cast<uint32_t>(rbin_mode) << RBIN_HDR_EVAL_MODE_SHIFT) & RBIN_HDR_EVAL_MODE_MASK)
              | RBIN_HDR_SCORES_CLAMPED;
    hdr.num_records = 0;
    hdr.num_games = 0;
    hdr.seed = opts.seed;
    hdr.nodes_per_move = opts.nodes;
    hdr.rand_plies_min = opts.rand_plies_min;
    hdr.rand_plies_max = opts.rand_plies_max;
    hdr.eval_tag = opts.eval_tag;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

    shared.ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!shared.ofs) {
        std::cerr << "error header_write_failed " << opts.out_path << std::endl;
        return 1;
    }

    std::cout << "datagen start out=" << opts.out_path
              << " games=" << opts.games
              << " positions=" << opts.target_positions
              << " nodes=" << opts.nodes
              << " threads=" << opts.threads
              << " rand_plies=" << opts.rand_plies_min << "-" << opts.rand_plies_max
              << " mode=" << opts.eval_mode_str
              << " seed=" << opts.seed
              << " hash=" << opts.hash_mb << "MB/t"
              << std::endl;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(opts.threads));
    for (int t = 0; t < opts.threads; ++t) {
        workers.emplace_back(worker_loop, std::cref(opts), std::cref(base_cfg), std::ref(shared));
    }

    // Wait with periodic progress logging
    std::atomic<bool> done_flag{false};
    std::thread logger([&]() {
        auto next_log = t0 + std::chrono::milliseconds(static_cast<int64_t>(opts.log_interval_s * 1000.0));
        while (!done_flag.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            auto now = std::chrono::steady_clock::now();
            if (now < next_log) continue;
            next_log = now + std::chrono::milliseconds(static_cast<int64_t>(opts.log_interval_s * 1000.0));
            double el = std::chrono::duration<double>(now - t0).count();
            uint64_t g = shared.games_done.load(std::memory_order_relaxed);
            uint64_t r = shared.records_saved.load(std::memory_order_relaxed);
            uint64_t n = shared.total_nodes.load(std::memory_order_relaxed);
            uint64_t wb = shared.wdl[RBIN_OUTCOME_BLACK_WIN].load(std::memory_order_relaxed);
            uint64_t wd = shared.wdl[RBIN_OUTCOME_DRAW].load(std::memory_order_relaxed);
            uint64_t ww = shared.wdl[RBIN_OUTCOME_WHITE_WIN].load(std::memory_order_relaxed);
            double gps = el > 0.0 ? static_cast<double>(g) / el : 0.0;
            double rps = el > 0.0 ? static_cast<double>(r) / el : 0.0;
            double nps = el > 0.0 ? static_cast<double>(n) / el : 0.0;
            double eta = -1.0;
            if (opts.target_positions > 0 && rps > 0.0) {
                eta = r < opts.target_positions ? static_cast<double>(opts.target_positions - r) / rps : 0.0;
            } else if (opts.games > 0 && gps > 0.0) {
                eta = g < opts.games ? static_cast<double>(opts.games - g) / gps : 0.0;
            }
            std::cout << std::fixed << std::setprecision(1)
                      << "datagen progress t=" << el << "s"
                      << " games=" << g << " (" << gps << "/s)"
                      << " pos=" << r << " (" << rps << "/s)"
                      << " nps=" << (nps / 1e6) << "M"
                      << " W/D/B=" << ww << "/" << wd << "/" << wb
                      << " prop=" << (shared.win_kinds[1] + shared.win_kinds[2] + shared.win_kinds[3])
                      << " corp=" << shared.win_kinds[4]
                      << " bon=" << shared.win_kinds[5]
                      << " adj=" << (shared.win_kinds[9] + shared.win_kinds[10])
                      << " maxp=" << shared.win_kinds[11];
            if (eta >= 0.0) std::cout << " eta=" << eta << "s";
            std::cout << std::endl;
        }
    });

    for (auto& th : workers) th.join();
    done_flag.store(true, std::memory_order_relaxed);
    logger.join();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    if (shared.io_error) {
        std::cerr << "error io_failure_during_datagen" << std::endl;
        shared.ofs.close();
        return 1;
    }

    // Finalize header with exact written counts
    hdr.num_records = shared.records_saved.load();
    hdr.num_games = shared.games_done.load();
    shared.ofs.seekp(0, std::ios::beg);
    shared.ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    shared.ofs.flush();
    bool flush_ok = static_cast<bool>(shared.ofs);
    shared.ofs.close();
    if (!flush_ok) {
        std::cerr << "error header_patch_failed " << opts.out_path << std::endl;
        return 1;
    }

    std::string sha256;
    if (opts.write_manifest) {
        bool hash_ok = false;
        sha256 = compute_file_sha256(opts.out_path, hash_ok);
        if (!hash_ok) {
            std::cerr << "error sha256_failed " << opts.out_path << std::endl;
            return 1;
        }
        if (!write_manifest(opts, hdr, shared, elapsed_s, sha256)) {
            return 1;
        }
    }

    double rps = elapsed_s > 0.0 ? static_cast<double>(hdr.num_records) / elapsed_s : 0.0;
    double gps = elapsed_s > 0.0 ? static_cast<double>(hdr.num_games) / elapsed_s : 0.0;
    std::cout << std::fixed << std::setprecision(2)
              << "datagen done out=" << opts.out_path
              << " games=" << hdr.num_games << " (" << gps << "/s)"
              << " pos=" << hdr.num_records << " (" << rps << "/s)"
              << " elapsed=" << elapsed_s << "s"
              << " W/D/B=" << shared.wdl[RBIN_OUTCOME_WHITE_WIN].load()
              << "/" << shared.wdl[RBIN_OUTCOME_DRAW].load()
              << "/" << shared.wdl[RBIN_OUTCOME_BLACK_WIN].load()
              << " errors=" << shared.errors.load();
    if (!sha256.empty()) std::cout << " sha256=" << sha256.substr(0, 16) << "...";
    std::cout << std::endl;

    return shared.errors.load() > 0 ? 2 : 0;
}

} // namespace rith
