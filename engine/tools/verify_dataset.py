#!/usr/bin/env python3
"""Independent validator, statistics reporter, and game-ID splitter for Asilo .rbin v1 datasets.

Validates binary header, file size, optional sidecar manifest SHA-256, every record's
structural invariants (unique squares, valid pyramid masks, capture bounds, outcome/stm/
win_kind ranges, finite bounded scores), exact deduplication rate, WDL/victory breakdown,
strict non-overlapping game-ID train/val split, and canonical cross-check of a random
sample against game/rithmomachia_core.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from game import rithmomachia_core as core  # noqa: E402

HEADER_FMT = "<4sIIIQQQIHH I12s"
# Explicit exact format: 4+4+4+4 + 8+8+8 + 4+2+2 + 4 + 12 = 64 bytes
HEADER_STRUCT = struct.Struct("<4sIIIQQQIHH I12s".replace(" ", ""))
assert HEADER_STRUCT.size == 64

RECORD_DTYPE = np.dtype([
    ("game_id", "<u4"),
    ("ply", "<u2"),
    ("stm", "u1"),
    ("outcome", "u1"),
    ("score_cp", "<i2"),
    ("win_kind", "u1"),
    ("pos_flags", "u1"),
    ("sq", "u1", (48,)),
    ("w_pyr_mask", "u1"),
    ("b_pyr_mask", "u1"),
    ("cap_bodies", "u1", (2,)),
    ("cap_value", "<u2", (2,)),
    ("quiet_clock", "u1"),
    ("cap_digits", "u1", (2,)),
    ("pad", "u1"),
])
assert RECORD_DTYPE.itemsize == 72

WIN_KIND_NAMES = {
    0: "unknown",
    1: "proper_magna",
    2: "proper_major",
    3: "proper_excell",
    4: "de_corpore",
    5: "de_bonis",
    6: "stalemate",
    7: "repetition",
    8: "quiet_clock",
    9: "adjudicated_win",
    10: "adjudicated_draw",
    11: "max_plies_draw",
}

EVAL_MODE_NAMES = {
    0: "classical_orig",
    1: "classical_tuned",
    2: "nnue",
    3: "other",
}

FLAG_NAMES = [
    "best_is_cap",
    "best_is_fly",
    "imm_proper_win",
    "in_random_opening",
    "stm_stat_threat",
    "opp_stat_threat",
    "score_is_mate",
    "pyr_damaged",
]

WHITE_PYR_PID = 13
BLACK_PYR_PID = 43


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_header(data: bytes) -> Dict[str, object]:
    (
        magic,
        version,
        record_size,
        flags,
        num_records,
        num_games,
        seed,
        nodes_per_move,
        rand_min,
        rand_max,
        eval_tag,
        reserved,
    ) = HEADER_STRUCT.unpack(data)
    return {
        "magic": magic,
        "version": version,
        "record_size": record_size,
        "flags": flags,
        "score_stm_pov": bool(flags & 1),
        "eval_mode_code": (flags >> 1) & 3,
        "eval_mode": EVAL_MODE_NAMES.get((flags >> 1) & 3, "unknown"),
        "scores_clamped": bool(flags & 8),
        "num_records": num_records,
        "num_games": num_games,
        "seed": seed,
        "nodes_per_move": nodes_per_move,
        "rand_plies_min": rand_min,
        "rand_plies_max": rand_max,
        "eval_tag": eval_tag,
        "reserved_nonzero": any(b != 0 for b in reserved),
    }


def record_to_rfn(rec: np.void, init_specs: List[Tuple[int, core.Piece]]) -> str:
    """Reconstruct canonical RFN string from a single .rbin record."""
    board: List[Optional[core.Piece]] = [None] * core.NUM_SQUARES
    for pid, (_init_sq, bp) in enumerate(init_specs):
        s = int(rec["sq"][pid])
        if s == 255:
            continue
        if pid == WHITE_PYR_PID:
            mask = int(rec["w_pyr_mask"])
        elif pid == BLACK_PYR_PID:
            mask = int(rec["b_pyr_mask"])
        else:
            mask = 0
        board[s] = core.Piece(pid, bp.color, bp.shape, bp.value, mask)

    sh_up = ("C", "T", "S", "P")
    sh_lo = ("c", "t", "s", "p")
    rank_strs: List[str] = []
    for r in range(core.RANKS - 1, -1, -1):
        toks: List[str] = []
        empty = 0
        for f in range(core.FILES):
            p = board[core.sq_index(f, r)]
            if p is None:
                empty += 1
                continue
            if empty:
                toks.append(str(empty))
                empty = 0
            ch = sh_up[p.shape] if p.color == core.WHITE else sh_lo[p.shape]
            if p.is_pyramid:
                spec = core.PYRAMID_LAYERS[p.color]
                layers = [str(val) for i, (val, _sh) in enumerate(spec) if (p.layer_mask >> i) & 1]
                toks.append(f"{ch}{p.current_value()}[{'.'.join(layers)}]")
            else:
                suf = "b" if pid_is_twin_b(p.piece_id) else ""
                toks.append(f"{ch}{p.value}{suf}")
        if empty:
            toks.append(str(empty))
        rank_strs.append(",".join(toks))

    stm_c = "w" if int(rec["stm"]) == 0 else "b"
    wb = int(rec["cap_bodies"][0])
    wv = int(rec["cap_value"][0])
    wd = int(rec["cap_digits"][0])
    bb = int(rec["cap_bodies"][1])
    bv = int(rec["cap_value"][1])
    bd = int(rec["cap_digits"][1])
    qc = int(rec["quiet_clock"])
    ply = int(rec["ply"])
    return f"{'/'.join(rank_strs)} {stm_c} {wb}/{wv}/{wd} {bb}/{bv}/{bd} {qc} {ply} std"


def pid_is_twin_b(pid: int) -> bool:
    return pid in (6, 33)


def check_sample_against_core(
    recs: np.ndarray,
    sample_count: int,
    seed: int,
) -> Tuple[int, List[str]]:
    errors: List[str] = []
    n = len(recs)
    if n == 0 or sample_count <= 0:
        return 0, errors

    init_specs = core._build_initial_pieces()
    # Initial piece totals per army
    init_vals = [0, 0]
    init_digits = [0, 0]
    for _sq, bp in init_specs:
        if bp.is_pyramid:
            v = sum(lv for lv, _sh in core.PYRAMID_LAYERS[bp.color])
        else:
            v = bp.value
        init_vals[bp.color] += v
        init_digits[bp.color] += core.count_digits(v)

    rng = random.Random(seed)
    idxs = rng.sample(range(n), min(sample_count, n))
    for idx in idxs:
        rec = recs[idx]
        # 1. Reconstruct via RFN round-trip in core
        rfn = record_to_rfn(rec, init_specs)
        try:
            gs = core.GameState.from_rfn(rfn)
        except Exception as exc:
            errors.append(f"rec[{idx}] from_rfn failed: {exc}")
            continue

        # 2. Verify saved non-terminal position is strictly ongoing
        if gs.outcome.status != "ongoing":
            errors.append(
                f"rec[{idx}] game={int(rec['game_id'])} ply={int(rec['ply'])} "
                f"is terminal in core: {gs.outcome.status} {gs.outcome.reason}"
            )
            continue

        # 3. Verify missing-piece body/value accounting matches captured tallies!
        # White captures Black pieces (color 1); Black captures White pieces (color 0).
        for capturer in (0, 1):
            victim = 1 - capturer
            missing_bodies = 0
            missing_val = 0
            for pid in range(victim * 24, (victim + 1) * 24):
                s = int(rec["sq"][pid])
                bp = init_specs[pid][1]
                if s == 255:
                    missing_bodies += 1
                    missing_val += bp.value if not bp.is_pyramid else sum(lv for lv, _ in core.PYRAMID_LAYERS[victim])
                elif bp.is_pyramid:
                    mask = int(rec["w_pyr_mask"]) if victim == 0 else int(rec["b_pyr_mask"])
                    full_val = sum(lv for lv, _ in core.PYRAMID_LAYERS[victim])
                    cur_val = sum(
                        lv for i, (lv, _sh) in enumerate(core.PYRAMID_LAYERS[victim])
                        if (mask >> i) & 1
                    )
                    missing_val += (full_val - cur_val)
            cb = int(rec["cap_bodies"][capturer])
            cv = int(rec["cap_value"][capturer])
            if cb != missing_bodies or cv != missing_val:
                errors.append(
                    f"rec[{idx}] tally mismatch capturer={capturer}: "
                    f"cap_bodies={cb} vs missing={missing_bodies}, "
                    f"cap_value={cv} vs missing={missing_val}"
                )

        # 4. Verify imm_proper_win flag (bit2) agrees with core legal moves
        imm_flag = bool(int(rec["pos_flags"]) & 4)
        # Check only if enemy-half count >= 2 for fast verification
        if imm_flag:
            stm = int(rec["stm"])
            found_win = False
            for mv in gs.generate_legal_moves():
                gs.apply_move(mv)
                if gs.outcome.status == "win" and gs.outcome.winner == stm and gs.outcome.category == "proper":
                    found_win = True
                    gs.undo()
                    break
                gs.undo()
            if not found_win:
                errors.append(f"rec[{idx}] pos_flag imm_proper_win=1 but core found no 1-ply proper win")

    return len(idxs), errors


def validate_chunked(recs: np.ndarray, chunk_size: int = 262144) -> Dict[str, object]:
    n = len(recs)
    bad_stm = 0
    bad_outcome = 0
    bad_win_kind = 0
    bad_score = 0
    bad_sq_val = 0
    dup_sq_pos = 0
    bad_w_pyr = 0
    bad_b_pyr = 0
    bad_cap_bodies = 0
    bad_cap_value = 0
    bad_quiet = 0
    bad_pad = 0
    game_consistency_errs = 0

    uniq_hashes = set()
    game_meta: Dict[int, Tuple[int, int]] = {}  # game_id -> (outcome, win_kind)
    wdl_pos = Counter()
    win_kind_pos = Counter()
    flag_counts = np.zeros(8, dtype=np.int64)
    score_sum = 0.0
    score_sq_sum = 0.0
    score_min = 32767
    score_max = -32768
    mate_count = 0
    ply_min = 65535
    ply_max = 0
    ply_sum = 0.0
    ply_hist = np.zeros(8, dtype=np.int64)  # [0-19,20-39,40-59,60-79,80-119,120-159,160-219,220+]
    raw_bytes_view = recs.view(np.uint8).reshape(n, 72)

    # Deduplication key slices: stm (6), sq[48] (12..59), w/b pyr masks (60..61), cap_bodies (62..63), cap_value (64..67)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        c = recs[start:end]

        stm = c["stm"]
        outcome = c["outcome"]
        wk = c["win_kind"]
        sc = c["score_cp"]
        sq = c["sq"]
        wp = c["w_pyr_mask"]
        bp = c["b_pyr_mask"]
        cb = c["cap_bodies"]
        cv = c["cap_value"]
        qc = c["quiet_clock"]
        pf = c["pos_flags"]
        pl = c["ply"]
        gid = c["game_id"]
        pad = c["pad"]

        bad_stm += int(np.count_nonzero(stm > 1))
        bad_outcome += int(np.count_nonzero(outcome > 2))
        bad_win_kind += int(np.count_nonzero(wk > 11))
        bad_score += int(np.count_nonzero(np.abs(sc.astype(np.int32)) > 30000))
        bad_sq_val += int(np.count_nonzero((sq >= 128) & (sq != 255)))
        bad_cap_bodies += int(np.count_nonzero(cb >= 8))
        bad_cap_value += int(np.count_nonzero(cv >= 500))
        bad_quiet += int(np.count_nonzero(qc >= 100))
        bad_pad += int(np.count_nonzero(pad != 0))

        # Pyramid mask validity:
        #   if captured (sq==255), mask must be 0
        #   if on board (sq<128), 1 <= mask <= full_mask
        w_on = sq[:, WHITE_PYR_PID] < 128
        b_on = sq[:, BLACK_PYR_PID] < 128
        bad_w_pyr += int(np.count_nonzero(w_on & ((wp == 0) | (wp >= 64))))
        bad_w_pyr += int(np.count_nonzero((~w_on) & (wp != 0)))
        bad_b_pyr += int(np.count_nonzero(b_on & ((bp == 0) | (bp >= 32))))
        bad_b_pyr += int(np.count_nonzero((~b_on) & (bp != 0)))

        # Duplicate square check (two on-board pieces sharing the same square 0..127)
        s_sorted = np.sort(sq, axis=1)
        diffs = (s_sorted[:, 1:] == s_sorted[:, :-1]) & (s_sorted[:, 1:] < 128)
        dup_sq_pos += int(np.count_nonzero(np.any(diffs, axis=1)))

        # Stats
        for v in (0, 1, 2):
            wdl_pos[v] += int(np.count_nonzero(outcome == v))
        uniq_wk, wk_cnts = np.unique(wk, return_counts=True)
        for u, cnt in zip(uniq_wk.tolist(), wk_cnts.tolist()):
            win_kind_pos[u] += cnt
        for b in range(8):
            flag_counts[b] += int(np.count_nonzero((pf >> b) & 1))

        sc_f = sc.astype(np.float64)
        score_sum += float(sc_f.sum())
        score_sq_sum += float((sc_f * sc_f).sum())
        score_min = min(score_min, int(sc.min()))
        score_max = max(score_max, int(sc.max()))
        mate_count += int(np.count_nonzero(np.abs(sc.astype(np.int32)) >= 29744))

        ply_min = min(ply_min, int(pl.min()))
        ply_max = max(ply_max, int(pl.max()))
        ply_sum += float(pl.astype(np.float64).sum())
        bins = np.searchsorted([20, 40, 60, 80, 120, 160, 220], pl, side="right")
        ply_hist += np.bincount(bins, minlength=8)

        # Unique position hashes (using BLAKE2b-64 over exact board+stm+masks+counters bytes)
        rb = raw_bytes_view[start:end]
        for row in range(end - start):
            # Extract bytes: stm(6), sq(12:60), wp/bp(60:62), cb(62:64), cv(64:68)
            rbytes = rb[row]
            key = rbytes[6:7].tobytes() + rbytes[12:68].tobytes()
            uniq_hashes.add(hashlib.blake2b(key, digest_size=8).digest())

        # Per-game outcome/win_kind consistency
        # Fast transition scan on chunk + dict merge
        for g_val, o_val, wk_val in zip(gid.tolist(), outcome.tolist(), wk.tolist()):
            prev = game_meta.get(g_val)
            cur = (o_val, wk_val)
            if prev is None:
                game_meta[g_val] = cur
            elif prev != cur:
                game_consistency_errs += 1

    wdl_games = Counter()
    win_kind_games = Counter()
    for o_val, wk_val in game_meta.values():
        wdl_games[o_val] += 1
        win_kind_games[wk_val] += 1

    mean_sc = score_sum / n if n else 0.0
    var_sc = max(0.0, score_sq_sum / n - mean_sc * mean_sc) if n else 0.0
    return {
        "errors": {
            "bad_stm": bad_stm,
            "bad_outcome": bad_outcome,
            "bad_win_kind": bad_win_kind,
            "bad_score": bad_score,
            "bad_sq_val": bad_sq_val,
            "dup_sq_pos": dup_sq_pos,
            "bad_w_pyr": bad_w_pyr,
            "bad_b_pyr": bad_b_pyr,
            "bad_cap_bodies": bad_cap_bodies,
            "bad_cap_value": bad_cap_value,
            "bad_quiet_clock": bad_quiet,
            "bad_pad": bad_pad,
            "game_consistency_errs": game_consistency_errs,
        },
        "num_games_observed": len(game_meta),
        "unique_game_ids": sorted(game_meta.keys()),
        "unique_positions_approx": len(uniq_hashes),
        "dedup_rate": (1.0 - len(uniq_hashes) / n) if n else 0.0,
        "wdl_positions": {
            "black_win": wdl_pos[0],
            "draw": wdl_pos[1],
            "white_win": wdl_pos[2],
        },
        "wdl_games": {
            "black_win": wdl_games[0],
            "draw": wdl_games[1],
            "white_win": wdl_games[2],
        },
        "win_kind_games": {WIN_KIND_NAMES.get(k, str(k)): v for k, v in sorted(win_kind_games.items())},
        "win_kind_positions": {WIN_KIND_NAMES.get(k, str(k)): v for k, v in sorted(win_kind_pos.items())},
        "flag_counts": {FLAG_NAMES[b]: int(flag_counts[b]) for b in range(8)},
        "score_stats_stm": {
            "min": score_min if n else 0,
            "max": score_max if n else 0,
            "mean": round(mean_sc, 2),
            "std": round(float(np.sqrt(var_sc)), 2),
            "mate_count": mate_count,
        },
        "ply_stats": {
            "min": ply_min if n else 0,
            "max": ply_max if n else 0,
            "mean": round(ply_sum / n, 2) if n else 0.0,
            "hist_bins": ["0-19", "20-39", "40-59", "60-79", "80-119", "120-159", "160-219", "220+"],
            "hist_counts": [int(x) for x in ply_hist.tolist()],
        },
    }


def make_game_split(
    game_ids: List[int],
    val_frac: float,
    seed: int,
    split_out: Path,
) -> Dict[str, object]:
    ids = list(game_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_frac))) if len(ids) >= 2 else 0
    val_ids = sorted(ids[:n_val])
    train_ids = sorted(ids[n_val:])
    overlap = set(train_ids).intersection(val_ids)
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping game_ids!"
    payload = {
        "split_type": "strict_game_id",
        "seed": seed,
        "val_frac": val_frac,
        "num_games_total": len(ids),
        "num_games_train": len(train_ids),
        "num_games_val": len(val_ids),
        "overlap_count": 0,
        "train_game_ids": train_ids,
        "val_game_ids": val_ids,
    }
    split_out.parent.mkdir(parents=True, exist_ok=True)
    split_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Asilo .rbin v1 Rithmomachia dataset integrity.")
    ap.add_argument("rbin", type=Path, help="Path to .rbin file")
    ap.add_argument("--manifest", type=Path, default=None, help="Sidecar .json manifest (default <rbin>.json)")
    ap.add_argument("--skip-sha", action="store_true", help="Skip SHA-256 verification against manifest")
    ap.add_argument("--core-sample", type=int, default=200, help="Random records to cross-check vs rithmomachia_core.py")
    ap.add_argument("--sample-seed", type=int, default=20261228)
    ap.add_argument("--write-split", type=Path, default=None, help="Write strict game-ID train/val split JSON")
    ap.add_argument("--val-frac", type=float, default=0.10, help="Validation game fraction (default 0.10)")
    ap.add_argument("--split-seed", type=int, default=20261228)
    ap.add_argument("--json-out", type=Path, default=None, help="Save verification report JSON")
    args = ap.parse_args()

    rbin_path: Path = args.rbin
    if not rbin_path.is_file():
        print(f"ERROR: file not found: {rbin_path}", file=sys.stderr)
        return 1

    fsize = rbin_path.stat().st_size
    if fsize < 64:
        print(f"ERROR: file too small ({fsize} bytes)", file=sys.stderr)
        return 1

    with rbin_path.open("rb") as f:
        hdr_bytes = f.read(64)
    hdr = parse_header(hdr_bytes)

    structural_errs: List[str] = []
    if hdr["magic"] != b"RTHN":
        structural_errs.append(f"bad magic: {hdr['magic']!r}")
    if hdr["version"] != 1:
        structural_errs.append(f"unsupported version: {hdr['version']}")
    if hdr["record_size"] != 72:
        structural_errs.append(f"unexpected record_size: {hdr['record_size']}")
    if hdr["reserved_nonzero"]:
        structural_errs.append("reserved header bytes are nonzero")
    expected_size = 64 + hdr["num_records"] * hdr["record_size"]
    if fsize != expected_size:
        structural_errs.append(f"file size {fsize} != expected {expected_size}")

    manifest_path = args.manifest or Path(str(rbin_path) + ".json")
    manifest_check = {"present": manifest_path.is_file(), "sha256_ok": None, "counts_ok": None}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_check["counts_ok"] = (
            manifest.get("num_records") == hdr["num_records"]
            and manifest.get("num_games") == hdr["num_games"]
        )
        if not manifest_check["counts_ok"]:
            structural_errs.append("manifest num_records/num_games mismatch with .rbin header")
        if not args.skip_sha and "sha256" in manifest:
            actual_sha = sha256_file(rbin_path)
            manifest_check["actual_sha256"] = actual_sha
            manifest_check["sha256_ok"] = (actual_sha == manifest["sha256"])
            if not manifest_check["sha256_ok"]:
                structural_errs.append(f"SHA-256 mismatch: actual={actual_sha} manifest={manifest['sha256']}")

    if structural_errs:
        print("FAILED header/manifest validation:", file=sys.stderr)
        for e in structural_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if hdr["num_records"] == 0:
        print("Dataset is empty (0 records).")
        return 0

    recs = np.memmap(rbin_path, dtype=RECORD_DTYPE, mode="r", offset=64, shape=(hdr["num_records"],))
    stats = validate_chunked(recs)
    err_sum = sum(stats["errors"].values())

    sampled, core_errs = check_sample_against_core(recs, args.core_sample, args.sample_seed)
    total_errs = err_sum + len(core_errs)

    split_summary = None
    if args.write_split is not None:
        split_summary = make_game_split(
            stats["unique_game_ids"], args.val_frac, args.split_seed, args.write_split
        )
        split_summary = {k: v for k, v in split_summary.items() if k not in ("train_game_ids", "val_game_ids")}

    report = {
        "file": str(rbin_path),
        "file_bytes": fsize,
        "header": {k: (v.decode("ascii", "replace") if isinstance(v, bytes) else v) for k, v in hdr.items()},
        "manifest_check": manifest_check,
        "stats": {k: v for k, v in stats.items() if k != "unique_game_ids"},
        "core_spot_check": {"sampled": sampled, "errors": core_errs},
        "split": split_summary,
        "ok": total_errs == 0,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Human-readable summary
    print(f"Dataset: {rbin_path} ({fsize / (1024 * 1024):.2f} MiB)")
    print(
        f"Header: v{hdr['version']} rec={hdr['record_size']}B mode={hdr['eval_mode']} "
        f"pov={'STM' if hdr['score_stm_pov'] else 'WHITE'} nodes={hdr['nodes_per_move']} "
        f"rand_plies={hdr['rand_plies_min']}-{hdr['rand_plies_max']} seed={hdr['seed']}"
    )
    print(
        f"Counts: games={stats['num_games_observed']} (hdr {hdr['num_games']}) "
        f"records={hdr['num_records']} unique={stats['unique_positions_approx']} "
        f"(dup_rate={stats['dedup_rate'] * 100:.2f}%)"
    )
    print(f"Manifest: {manifest_check}")
    print(f"WDL (games): {stats['wdl_games']}")
    print(f"WDL (pos):   {stats['wdl_positions']}")
    print(f"Win kinds (games): {stats['win_kind_games']}")
    print(f"Score (STM cp): {stats['score_stats_stm']}")
    print(f"Ply stats: {stats['ply_stats']}")
    print(f"Pos flags: {stats['flag_counts']}")
    print(f"Core spot-check: {sampled} sampled, {len(core_errs)} errors")
    if split_summary:
        print(f"Split written: {args.write_split} -> {split_summary}")
    print(f"Invariant errors: {stats['errors']}")
    if core_errs:
        for e in core_errs[:20]:
            print(f"  CORE ERR: {e}", file=sys.stderr)
    print("STATUS:", "PASS" if total_errs == 0 else "FAIL")
    return 0 if total_errs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
