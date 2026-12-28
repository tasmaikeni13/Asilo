"""Fast memory-mapped / vectorized loader & strict game-ID splitter for .rbin v1 datasets."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

HEADER_FMT = "<4sIIIQQQIHHI12s"
HEADER_SIZE = 64
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE

# Exact 72-byte packed record matching engine/src/datagen.h proposal (#8)
RECORD_DTYPE = np.dtype(
    [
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
    ],
    align=False,
)
assert RECORD_DTYPE.itemsize == 72

FLAG_SCORE_STM_POV = 1 << 0
FLAG_SCORES_CLAMPED = 1 << 3

POS_BEST_IS_CAP = 1 << 0
POS_BEST_IS_FLY = 1 << 1
POS_IMM_PROPER_WIN = 1 << 2
POS_RAND_OPENING = 1 << 3
POS_STM_STAT_THREAT = 1 << 4
POS_OPP_STAT_THREAT = 1 << 5
POS_SCORE_IS_MATE = 1 << 6
POS_PYR_DAMAGED = 1 << 7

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


def read_rbin_header(path: str | Path) -> Dict:
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"{p}: truncated header ({len(raw)} bytes)")
    magic, ver, rec_sz, flags, num_rec, num_games, seed, nodes, rmin, rmax, eval_tag, _ = struct.unpack(
        HEADER_FMT, raw
    )
    if magic != b"RTHN":
        raise ValueError(f"{p}: bad magic {magic!r}")
    if ver != 1:
        raise ValueError(f"{p}: unsupported version {ver}")
    if rec_sz != RECORD_DTYPE.itemsize:
        raise ValueError(f"{p}: record_size mismatch {rec_sz} != {RECORD_DTYPE.itemsize}")
    expected_bytes = HEADER_SIZE + num_rec * rec_sz
    actual_bytes = p.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{p}: file size mismatch {actual_bytes} != {expected_bytes}")
    return {
        "magic": magic.decode("ascii"),
        "version": int(ver),
        "record_size": int(rec_sz),
        "flags": int(flags),
        "score_stm_pov": bool(flags & FLAG_SCORE_STM_POV),
        "eval_mode": int((flags >> 1) & 3),
        "scores_clamped": bool(flags & FLAG_SCORES_CLAMPED),
        "num_records": int(num_rec),
        "num_games": int(num_games),
        "seed": int(seed),
        "nodes_per_move": int(nodes),
        "rand_plies_min": int(rmin),
        "rand_plies_max": int(rmax),
        "eval_tag": int(eval_tag),
    }


def load_rbin(path: str | Path, max_records: int | None = None) -> Tuple[Dict, np.ndarray]:
    """Load .rbin header and records as a contiguous NumPy structured array."""
    p = Path(path)
    hdr = read_rbin_header(p)
    n = hdr["num_records"] if max_records is None else min(hdr["num_records"], max_records)
    recs = np.fromfile(p, dtype=RECORD_DTYPE, count=n, offset=HEADER_SIZE)
    if len(recs) != n:
        raise ValueError(f"{p}: short read {len(recs)} != {n}")
    return hdr, recs


def game_id_train_val_split(
    recs: np.ndarray,
    val_frac: float = 0.10,
    seed: int = 42,
    split_json: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Strict game-ID-level split returning (train_idx, val_idx, stats). Asserts 0 overlap."""
    gids = recs["game_id"]
    unique_gids = np.unique(gids)
    if split_json is not None and Path(split_json).exists():
        data = json.loads(Path(split_json).read_text(encoding="utf-8"))
        val_set = np.array(sorted(set(data["val_game_ids"])), dtype=np.uint32)
        val_mask = np.isin(gids, val_set)
        train_mask = ~val_mask
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(unique_gids)
        n_val = max(1, int(round(len(unique_gids) * val_frac)))
        val_set = np.sort(perm[:n_val])
        val_mask = np.isin(gids, val_set)
        train_mask = ~val_mask

    train_idx = np.nonzero(train_mask)[0]
    val_idx = np.nonzero(val_mask)[0]

    tr_g = np.unique(gids[train_idx])
    va_g = np.unique(gids[val_idx])
    overlap = np.intersect1d(tr_g, va_g)
    assert overlap.size == 0, f"DATA LEAKAGE: {overlap.size} overlapping game_ids!"

    stats = {
        "total_games": int(len(unique_gids)),
        "train_games": int(len(tr_g)),
        "val_games": int(len(va_g)),
        "overlap_games": int(overlap.size),
        "train_positions": int(len(train_idx)),
        "val_positions": int(len(val_idx)),
        "val_frac_actual": float(len(val_idx) / max(1, len(recs))),
    }
    return train_idx, val_idx, stats


def filter_positions(
    recs: np.ndarray,
    drop_rand_opening: bool = True,
    drop_mate_scores: bool = True,
    drop_imm_proper: bool = False,
    drop_captures: bool = False,
    max_abs_score: int = 12000,
    min_ply: int = 0,
) -> np.ndarray:
    """Return boolean mask keeping clean training/validation positions."""
    pf = recs["pos_flags"]
    mask = np.ones(len(recs), dtype=bool)
    if drop_rand_opening:
        mask &= (pf & POS_RAND_OPENING) == 0
    if drop_mate_scores:
        mask &= (pf & POS_SCORE_IS_MATE) == 0
    if drop_imm_proper:
        mask &= (pf & POS_IMM_PROPER_WIN) == 0
    if drop_captures:
        mask &= (pf & POS_BEST_IS_CAP) == 0
    if max_abs_score > 0:
        mask &= np.abs(recs["score_cp"].astype(np.int32)) <= max_abs_score
    if min_ply > 0:
        mask &= recs["ply"] >= min_ply
    return mask


def stm_targets(hdr: Dict, recs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (score_stm_cp float32, wdl_stm float32 in {0.0, 0.5, 1.0})."""
    stm = recs["stm"].astype(np.int8)
    raw_score = recs["score_cp"].astype(np.float32)
    if hdr["score_stm_pov"]:
        score_stm = raw_score
    else:
        score_stm = np.where(stm == 0, raw_score, -raw_score)
    outcome_w = recs["outcome"].astype(np.float32) * 0.5  # 0=B(0.0), 1=D(0.5), 2=W(1.0)
    wdl_stm = np.where(stm == 0, outcome_w, 1.0 - outcome_w).astype(np.float32)
    return score_stm, wdl_stm
