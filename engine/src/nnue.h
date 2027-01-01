#pragma once

#include "position.h"
#include "types.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace rith::nnue {

// Versioned binary format (.rnnue) constants
constexpr char RNNUE_MAGIC[5] = "RNNU";
constexpr uint32_t RNNUE_VERSION = 1;
constexpr uint32_t RNNUE_MAX_HIDDEN = 512;
constexpr uint32_t RNNUE_MAX_BUCKETS = 16;
constexpr int RNNUE_STACK_SIZE = MAX_PLY + 16;

// Feature schema identifiers (kept in sync with nnue/features.py)
enum PerspectiveMode : uint8_t {
    PERSP_SINGLE = 0,          // Canonical White-up board (48*128 base)
    PERSP_DUAL_ASYM = 1,       // Dual perspective, unaliased (is_enemy*48+pid)*128 + rel_sq
    PERSP_DUAL_ASYM_SHARED = 2 // Dual perspective + shared (is_enemy, shape, rel_sq) & val_rank
};

enum ActivationMode : uint8_t {
    ACT_CRELU = 0,
    ACT_SCRELU = 1,
    ACT_PAIRWISE = 2
};

enum BucketMode : uint8_t {
    BUCKET_NONE = 0,      // 1 bucket (or 2 STM heads if PERSP_SINGLE)
    BUCKET_URGENCY4 = 1,  // 4 buckets on common-victory urgency
    BUCKET_URGENCY8 = 2   // 4 common-urgency x 2 proper-race levels
};

struct Header {
    char magic[4]{};
    uint32_t version = 0;
    uint32_t feature_schema_ver = 0;
    uint32_t num_features = 0;
    uint16_t hidden_size = 0;
    uint8_t num_persp = 0;       // 1 = single, 2 = dual
    uint8_t persp_mode = 0;
    uint8_t activation = 0;      // 0 = CReLU, 1 = SCReLU
    uint8_t bucket_mode = 0;
    uint8_t num_buckets = 1;
    uint8_t pyr_mode = 0;        // 0=none, 1=bits, 2=bits+sq
    uint8_t cnt_mode = 0;        // 0=none, 1=therm, 2=therm+eh
    uint8_t quiet_mode = 0;      // 0=none, 1=therm8
    uint8_t flags = 0;           // bit0 = stm_out_split (for single), bit1 = has_ft_bias
    uint8_t hl_mode = 0;         // 0=none, 1=half-line collinear occupancy (>=2, >=3) (152 feats)
    int32_t qa = 255;            // FT quantization scale
    int32_t qb = 64;             // Output weight quantization scale
    int32_t scale_cp = 400;      // Eval output centipawn scale
    uint32_t weight_sha256_head = 0;
    uint8_t triad_mode = 0;      // 0=none, 1=exact 2-of-3 AP/GP/HP + 3-of-3 off-line (176 feats)
    uint8_t siege_mode = 0;      // 0=none, 1=exact Siege / near-Siege flags (12 feats)
    uint8_t res0_pad[2]{};
    uint32_t reserved[4]{};
};

static_assert(sizeof(Header) == 64, "RNNUE Header must be 64 bytes");

class Network {
public:
    Network() = default;

    bool load(const std::string& path, std::string& err);
    void clear() noexcept;
    bool is_loaded() const noexcept { return loaded_; }
    const Header& header() const noexcept { return hdr_; }
    const std::string& loaded_path() const noexcept { return path_; }

    // Full scratch evaluation (checks terminal outcome, then evaluate_raw)
    int32_t evaluate_full(const Position& pos) const noexcept;
    // Raw neural evaluation ignoring terminal status (used by parity audit)
    int32_t evaluate_raw(const Position& pos) const noexcept;

    // Raw feature-index extraction helpers (used by both full recompute and AccStack)
    int extract_features(const Position& pos, int perspective, int* out_idx, int max_out) const noexcept;
    int select_bucket(const Position& pos) const noexcept;

    // Output layer forward pass from computed accumulator(s)
    int32_t forward_output(const int16_t* acc_stm, const int16_t* acc_nstm,
                           int stm, int bucket) const noexcept;

    // Feature offset helpers for incremental updates
    struct Layout {
        int base_piece_sq = 0;
        int shape_sq_off = -1;
        int val_rank_off = -1;
        int pyr_bits_off = -1;
        int pyr_sq_off = -1;
        int cap_bodies_off = -1;
        int cap_value_off = -1;
        int enemy_half_off = -1;
        int quiet_off = -1;
        int hl_off = -1;
        int triad_off = -1;
        int siege_off = -1;
        int total = 0;
    };
    const Layout& layout() const noexcept { return layout_; }

    void refresh_accumulator(const Position& pos, int perspective, int16_t* acc) const noexcept;
    void add_feature(int feat_idx, int16_t* acc) const noexcept;
    void sub_feature(int feat_idx, int16_t* acc) const noexcept;

    void dump_info(std::ostream& os) const;

    // Stats / diagnostics for parity audits
    static bool using_avx2() noexcept;

private:
    bool loaded_ = false;
    std::string path_;
    Header hdr_{};
    Layout layout_{};

    // 32-byte aligned storage for AVX2 SIMD loads/stores
    std::vector<int16_t> ft_weights_; // [num_features * hidden_size] (64-byte aligned base via custom offset)
    std::vector<int16_t> ft_bias_;    // [hidden_size]
    std::vector<int16_t> out_weights_;// [num_buckets * (num_persp * hidden_size)]
    std::vector<int32_t> out_bias_;   // [num_buckets]

    const int16_t* ft_w_aligned_ = nullptr;
    const int16_t* ft_b_aligned_ = nullptr;
    const int16_t* out_w_aligned_ = nullptr;

    // Backing buffers with 32-byte alignment padding
    std::vector<uint8_t> aligned_blob_;
    size_t ft_w_stride_ = 0;
};

struct alignas(32) AccSlot {
    int16_t values[2][RNNUE_MAX_HIDDEN];
    const StateInfo* st_ptr = nullptr;
    uint64_t hash = 0;
    uint16_t cap_value[2]{0, 0};
    uint8_t cap_bodies[2]{0, 0};
    uint8_t eh_count[2]{0, 0};
    uint8_t hl_cnt[2][38]{};
    uint64_t triad_live[2]{0, 0};
    uint64_t triad_eh[2]{0, 0};
    uint16_t triad_glob[2]{0, 0};
    uint8_t siege_bits[2]{0, 0};
    uint8_t siege_tot[2][4]{};       // [color][0=n_siege, 1=n_big_siege, 2=n_near, 3=n_big_near]
    uint8_t piece_siege[NUM_PIECES]{}; // bit0=near, bit1=siege, bit2=big(val>=64)
    int16_t quiet_clock = 0;
    uint8_t side_to_move = 0;
    uint8_t valid = 0;
};

// Per-worker lazy incremental accumulator stack (zero locking, safe for Lazy SMP)
struct AccStack {
    AccSlot slots[RNNUE_STACK_SIZE];
    const Network* net = nullptr;

    AccStack() noexcept { reset(); }

    void bind(const Network* network) noexcept {
        net = network;
        reset();
    }

    void reset() noexcept {
        for (int i = 0; i < RNNUE_STACK_SIZE; ++i) {
            slots[i].valid = 0;
            slots[i].st_ptr = nullptr;
        }
    }

    void mark_dirty(int ply) noexcept {
        if (ply >= 0 && ply < RNNUE_STACK_SIZE) {
            slots[ply].valid = 0;
            slots[ply].st_ptr = nullptr;
        }
    }

    int32_t evaluate(const Position& pos, int ply) noexcept;
    bool verify_accumulator_parity(const Position& pos, int ply) noexcept;

private:
    bool slot_matches(const AccSlot& s, const Position& pos, const StateInfo* st, int stm) const noexcept;
    void apply_step_delta(const Position& pos, const AccSlot& prev_slot, AccSlot& cur_slot,
                          const StateInfo* cur_st, int prev_stm, int cur_stm) const noexcept;
    void stamp_slot(AccSlot& s, const StateInfo* st, int stm) const noexcept;
};

// CLI parity test harness invoked by main.cpp --nnue-parity <sample_file>
int run_parity_cli(const Network& net, const std::string& sample_path);

} // namespace rith::nnue
