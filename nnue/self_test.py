"""Self-test verifying .rbin loader, feature schemas, RithNNUE export, and C++ AVX2/scalar parity."""

from __future__ import annotations

import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from export_rnnue import export_rnnue
from features import (
    ACT_CRELU,
    ACT_PAIRWISE,
    ACT_SCRELU,
    BUCKET_NONE,
    BUCKET_URGENCY4,
    BUCKET_URGENCY8,
    FeatureSchema,
    GPUFeatureExtractor,
    PERSP_DUAL_ASYM,
    PERSP_DUAL_ASYM_SHARED,
    PERSP_SINGLE,
)
from model import RithNNUE
from rbin_loader import HEADER_FMT, RECORD_DTYPE, load_rbin, game_id_train_val_split

INIT_SQ = np.array([
    26, 27, 28, 29, 16, 17, 18, 19, 20, 21, 22, 23,
    8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 6, 7,
    98, 99, 100, 101, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 126, 127,
], dtype=np.uint8)


def make_synthetic_rbin(path: Path, n_games: int = 20, pos_per_game: int = 12) -> None:
    rng = np.random.default_rng(7)
    n = n_games * pos_per_game
    recs = np.zeros(n, dtype=RECORD_DTYPE)
    k = 0
    for g in range(n_games):
        out = int(g % 3)
        for p in range(pos_per_game):
            r = recs[k]
            r["game_id"] = g
            r["ply"] = p + 6
            r["stm"] = p % 2
            r["outcome"] = out
            r["score_cp"] = int(rng.integers(-900, 900))
            r["win_kind"] = 1
            r["pos_flags"] = 0
            # Random valid subset of unique squares
            sq = np.full(48, 255, dtype=np.uint8)
            alive = rng.random(48) > 0.2
            alive[13] = rng.random() > 0.15
            alive[43] = rng.random() > 0.15
            chosen_sq = rng.choice(128, size=int(alive.sum()), replace=False).astype(np.uint8)
            sq[alive] = chosen_sq
            r["sq"] = sq
            r["w_pyr_mask"] = int(rng.integers(1, 64)) if alive[13] else 0
            r["b_pyr_mask"] = int(rng.integers(1, 32)) if alive[43] else 0
            r["cap_bodies"] = [int(rng.integers(0, 7)), int(rng.integers(0, 7))]
            r["cap_value"] = [int(rng.integers(0, 495)), int(rng.integers(0, 495))]
            r["quiet_clock"] = int(rng.integers(0, 98))
            k += 1

    hdr = struct.pack(HEADER_FMT, b"RTHN", 1, 72, 9, n, n_games, 7, 1000, 6, 8, 0, b"\x00" * 12)
    with path.open("wb") as f:
        f.write(hdr)
        f.write(recs.tobytes())


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    tmp_dir = Path(tempfile.mkdtemp(prefix="rith_nnue_test_"))
    rbin = tmp_dir / "synth.rbin"
    make_synthetic_rbin(rbin, n_games=30, pos_per_game=15)

    hdr, recs = load_rbin(rbin)
    assert hdr["score_stm_pov"] is True
    tr, va, stats = game_id_train_val_split(recs, val_frac=0.2, seed=42)
    assert stats["overlap_games"] == 0

    schemas = [
        ("single_stms_screlu", FeatureSchema(PERSP_SINGLE, 1, 1, 1, BUCKET_URGENCY4, True), 64, ACT_SCRELU),
        ("dual_asym_crelu", FeatureSchema(PERSP_DUAL_ASYM, 1, 1, 0, BUCKET_NONE, False), 64, ACT_CRELU),
        ("dual_shared_p2_b8_screlu", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 1, BUCKET_URGENCY8, False), 128, ACT_SCRELU),
        ("dual_shared_p2_pairwise", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 1, BUCKET_URGENCY4, False, hl_mode=1), 128, ACT_PAIRWISE),
        ("single_stms_hl1_screlu", FeatureSchema(PERSP_SINGLE, 1, 2, 0, BUCKET_NONE, True, hl_mode=1), 64, ACT_SCRELU),
        ("single_stms_pairwise", FeatureSchema(PERSP_SINGLE, 1, 1, 0, BUCKET_NONE, True), 64, ACT_PAIRWISE),
    ]

    # Build tiny C++ test executables (AVX2 and SCALAR)
    driver_cpp = tmp_dir / "nnue_parity_driver.cpp"
    driver_cpp.write_text(
        r'''
#include "bitboard.h"
#include "movegen.h"
#include "nnue.h"
#include "tables.h"
#include <iostream>
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    rith::init_bitboards();
    rith::init_tables();
    rith::nnue::Network net;
    std::string err;
    if (!net.load(argv[1], err)) {
        std::cerr << "LOAD FAIL: " << err << "\n";
        return 2;
    }
    net.dump_info(std::cout);
    int rc = rith::nnue::run_parity_cli(net, argv[2]);
    if (rc != 0) return rc;

    // Also verify incremental AccStack == evaluate_full across 250 random plies + null moves + reset
    rith::Position pos;
    rith::StateInfo pool[300];
    pos.set_startpos(pool[0]);
    rith::nnue::AccStack stack;
    stack.bind(&net);
    uint64_t rng = 0x123456789ABCDEFULL;
    int ply = 0;
    for (int step = 0; step < 250 && pos.st->outcome.status == rith::STATUS_ONGOING; ++step) {
        if (!stack.verify_accumulator_parity(pos, ply)) {
            std::cerr << "INC PARITY FAIL at step=" << step << " ply=" << ply << "\n";
            return 3;
        }
        // Periodically test null move make/unmake
        if ((step % 17) == 5 && ply + 1 < 280) {
            pos.make_null_move(pool[ply + 1]);
            stack.mark_dirty(ply + 1);
            if (!stack.verify_accumulator_parity(pos, ply + 1)) {
                std::cerr << "NULL MOVE INC PARITY FAIL at step=" << step << "\n";
                return 4;
            }
            pos.unmake_null_move();
        }
        rith::Move moves[rith::MAX_MOVES];
        int nm = rith::generate_all_moves(pos, moves);
        if (nm <= 0) break;
        rng = rith::splitmix64_step(rng);
        rith::Move m = moves[rng % nm];
        if (ply + 1 >= rith::nnue::RNNUE_STACK_SIZE - 2) {
            // Test set_rfn + reset
            std::string rfn = pos.to_rfn();
            if (!pos.set_rfn(rfn, pool[0])) return 5;
            stack.reset();
            ply = 0;
            continue;
        }
        pos.make_move(m, pool[ply + 1]);
        ++ply;
        stack.mark_dirty(ply);
    }
    return 0;
}
''',
        encoding="utf-8",
    )
    src_dir = root / "engine" / "src"
    common_cpp = [
        str(src_dir / "bitboard.cpp"),
        str(src_dir / "tables.cpp"),
        str(src_dir / "position.cpp"),
        str(src_dir / "movegen.cpp"),
        str(src_dir / "nnue.cpp"),
        str(driver_cpp),
    ]
    exe_avx2 = tmp_dir / "test_avx2.exe"
    exe_scalar = tmp_dir / "test_scalar.exe"
    subprocess.check_call(["g++", "-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-unused-parameter", f"-I{src_dir}", *common_cpp, "-o", str(exe_avx2)])
    subprocess.check_call(["g++", "-std=c++20", "-O3", "-march=native", "-DNO_AVX2", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-unused-parameter", f"-I{src_dir}", *common_cpp, "-o", str(exe_scalar)])

    for name, schema, H, act in schemas:
        torch.manual_seed(123)
        model = RithNNUE(schema, hidden_size=H, activation=act, qa=255, qb=64, scale_cp=400)
        with torch.no_grad():
            model.ft_weight[: schema.num_features].normal_(0.0, 0.08)
            model.ft_bias.normal_(0.0, 0.25)
            model.out_weight.normal_(0.0, 0.2)
            model.out_bias.normal_(0.0, 0.1)
        model.clamp_for_quantization()
        ckpt = tmp_dir / f"{name}.pt"
        torch.save({"config": {
            "schema": {
                "persp_mode": schema.persp_mode,
                "pyr_mode": schema.pyr_mode,
                "cnt_mode": schema.cnt_mode,
                "quiet_mode": schema.quiet_mode,
                "bucket_mode": schema.bucket_mode,
                "stm_out_split": schema.stm_out_split,
                "hl_mode": schema.hl_mode,
            },
            "hidden_size": H, "activation": act, "qa": 255, "qb": 64, "scale_cp": 400,
        }, "model_state": model.state_dict()}, ckpt)
        rnnue = tmp_dir / f"{name}.rnnue"
        rpar = tmp_dir / f"{name}.rpar"
        export_rnnue(ckpt, rnnue, rbin, rpar, parity_count=80)

        out_a = subprocess.check_output([str(exe_avx2), str(rnnue), str(rpar)], text=True).strip()
        out_s = subprocess.check_output([str(exe_scalar), str(rnnue), str(rpar)], text=True).strip()
        print(f"[{name}] AVX2:   {out_a}")
        print(f"[{name}] SCALAR: {out_s}")
        assert "exact_quant_match=" in out_a
        assert "max_quant_diff=0" in out_a, f"AVX2 mismatch for {name}: {out_a}"
        assert "max_quant_diff=0" in out_s, f"SCALAR mismatch for {name}: {out_s}"
        assert "acc_near_overflow=0" in out_a
        # Confirm AVX2 and SCALAR produce identical parity line (modulo simd tag)
        assert out_a.replace("AVX2", "X") == out_s.replace("SCALAR", "X"), f"AVX2 vs SCALAR diverged:\n{out_a}\n{out_s}"

    # Test corrupt/invalid .rnnue rejection
    bad = tmp_dir / "bad.rnnue"
    bad.write_bytes(b"NOPE" + b"\x00" * 100)
    rc = subprocess.call([str(exe_avx2), str(bad), str(rpar)])
    assert rc == 2, f"Expected load rejection exit code 2, got {rc}"
    print("ALL SELF-TESTS PASSED (Python == AVX2 == SCALAR bit-exact, corrupt file rejected)!")


if __name__ == "__main__":
    main()
