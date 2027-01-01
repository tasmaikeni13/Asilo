"""Rithmomachia-native NNUE feature schemas & fast GPU vectorized index extraction.

Kept strictly bit-exact with engine/src/nnue.cpp and engine/src/tables.cpp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

NUM_SQUARES = 128
NUM_PIECES = 48
RANKS = 16
WHITE_PYR_PID = 13
BLACK_PYR_PID = 43
WHITE_PYR_LAYERS = 6
BLACK_PYR_LAYERS = 5
TOTAL_PYR_LAYERS = 11

# Exact order matching engine/src/tables.cpp PIECE_SPECS[0..47]
PIECE_COLORS = np.array([0] * 24 + [1] * 24, dtype=np.int64)
PIECE_SHAPES = np.array(
    [
        # White 0..23
        0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 2, 3, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
        # Black 24..47
        0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 1, 1, 2, 3, 2, 2, 2, 2,
    ],
    dtype=np.int64,
)
PIECE_VALUES = np.array(
    [
        # White 0..23
        2, 4, 6, 8, 72, 42, 4, 16, 36, 64, 20, 6,
        153, 91, 81, 49, 25, 9, 45, 15, 289, 169, 81, 25,
        # Black 24..47
        9, 7, 5, 3, 12, 30, 81, 49, 25, 9, 56, 90,
        28, 66, 16, 36, 64, 100, 120, 190, 49, 121, 225, 361,
    ],
    dtype=np.int64,
)

W_PYR_VALS = np.array([1, 4, 9, 16, 25, 36], dtype=np.int64)
B_PYR_VALS = np.array([16, 25, 36, 49, 64], dtype=np.int64)

CAP_VAL_THRESHOLDS = np.array(
    [
        20, 40, 60, 80, 100, 120, 139, 160,
        185, 211, 240, 275, 300, 325, 347, 365,
        385, 405, 425, 445, 460, 475, 488, 495,
    ],
    dtype=np.int64,
)
QUIET_THRESHOLDS = np.array([30, 50, 65, 75, 82, 88, 93, 97], dtype=np.int64)

# Enum values matching engine/src/nnue.h
PERSP_SINGLE = 0
PERSP_DUAL_ASYM = 1
PERSP_DUAL_ASYM_SHARED = 2

ACT_CRELU = 0
ACT_SCRELU = 1
ACT_PAIRWISE = 2

BUCKET_NONE = 0
BUCKET_URGENCY4 = 1
BUCKET_URGENCY8 = 2


def value_bucket_np(v: np.ndarray) -> np.ndarray:
    b = np.full(v.shape, 5, dtype=np.int64)
    b = np.where(v <= 153, 4, b)
    b = np.where(v <= 81, 3, b)
    b = np.where(v <= 49, 2, b)
    b = np.where(v <= 25, 1, b)
    b = np.where(v <= 12, 0, b)
    return b


def build_pyr_total_lut() -> Tuple[np.ndarray, np.ndarray]:
    w_lut = np.zeros(64, dtype=np.int64)
    for m in range(64):
        w_lut[m] = sum(int(W_PYR_VALS[i]) for i in range(6) if (m >> i) & 1)
    b_lut = np.zeros(32, dtype=np.int64)
    for m in range(32):
        b_lut[m] = sum(int(B_PYR_VALS[i]) for i in range(5) if (m >> i) & 1)
    return w_lut, b_lut


def build_half_line_mats() -> Tuple[np.ndarray, np.ndarray]:
    """Exact match to engine/src/bitboard.cpp HALF_LINES[half][38]: returns (half0 [128,38], half1 [128,38])."""
    out = []
    for half in (0, 1):
        r0 = half * 8
        mat = np.zeros((128, 38), dtype=np.float32)
        idx = 0
        for dr in range(8):
            for f in range(8):
                mat[(r0 + dr) * 8 + f, idx] = 1.0
            idx += 1
        for f in range(8):
            for dr in range(8):
                mat[(r0 + dr) * 8 + f, idx] = 1.0
            idx += 1
        for d in range(-5, 6):
            for dr in range(8):
                f = dr + d
                if 0 <= f < 8:
                    mat[(r0 + dr) * 8 + f, idx] = 1.0
            idx += 1
        for s in range(2, 13):
            for dr in range(8):
                f = s - dr
                if 0 <= f < 8:
                    mat[(r0 + dr) * 8 + f, idx] = 1.0
            idx += 1
        assert idx == 38
        out.append(mat)
    return out[0], out[1]


def build_triad_cands_np() -> np.ndarray:
    """Exact match to check_pair_completions() in engine/src/nnue.cpp: [362,362,9] (0..2=AP, 3..5=GP, 6..8=HP)."""
    tbl = np.zeros((362, 362, 9), dtype=np.int64)
    for a in range(1, 362):
        for b in range(a + 1, 362):
            def ok(t: int) -> int:
                return t if (1 <= t <= 361 and t != a and t != b) else 0

            d = b - a
            tbl[a, b, 0] = ok(b + d)
            tbl[a, b, 1] = ok(a - d)
            if ((a + b) & 1) == 0:
                tbl[a, b, 2] = ok((a + b) >> 1)

            bb = b * b
            if bb % a == 0:
                tbl[a, b, 3] = ok(bb // a)
            aa = a * a
            if aa % b == 0:
                tbl[a, b, 4] = ok(aa // b)
            prod = a * b
            r = int(math.sqrt(float(prod)) + 0.5)
            if r * r == prod and a < r < b:
                tbl[a, b, 5] = ok(r)

            ab = a * b
            den1 = 2 * a - b
            if den1 > 0 and ab % den1 == 0:
                tbl[a, b, 6] = ok(ab // den1)
            den2 = 2 * b - a
            if den2 > 0 and ab % den2 == 0:
                tbl[a, b, 7] = ok(ab // den2)
            two_ab = 2 * ab
            if two_ab % (a + b) == 0:
                tbl[a, b, 8] = ok(two_ab // (a + b))
    return tbl


def build_sq_pair_hl_np() -> Tuple[np.ndarray, np.ndarray]:
    """Return (half0 [128,128], half1 [128,128]) half-line index for collinear square pairs, else -1."""
    mats = []
    for half in (0, 1):
        r0 = half * 8
        m = np.full((128, 128), -1, dtype=np.int64)
        lines = []
        for dr in range(8):
            lines.append([(r0 + dr) * 8 + f for f in range(8)])
        for f in range(8):
            lines.append([(r0 + dr) * 8 + f for dr in range(8)])
        for d in range(-5, 6):
            lines.append([(r0 + dr) * 8 + (dr + d) for dr in range(8) if 0 <= dr + d < 8])
        for s in range(2, 13):
            lines.append([(r0 + dr) * 8 + (s - dr) for dr in range(8) if 0 <= s - dr < 8])
        assert len(lines) == 38
        for li, sqs in enumerate(lines):
            for i in range(len(sqs)):
                for j in range(i + 1, len(sqs)):
                    s1, s2 = sqs[i], sqs[j]
                    assert m[s1, s2] == -1
                    m[s1, s2] = li
                    m[s2, s1] = li
        mats.append(m)
    return mats[0], mats[1]


def build_orth1_np() -> Tuple[np.ndarray, np.ndarray]:
    mat = np.zeros((128, 128), dtype=np.float32)
    cnt = np.zeros(128, dtype=np.float32)
    for sq in range(128):
        r, f = sq >> 3, sq & 7
        for dr, df in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nf = r + dr, f + df
            if 0 <= nr < 16 and 0 <= nf < 8:
                mat[sq, nr * 8 + nf] = 1.0
                cnt[sq] += 1.0
    return mat, cnt


@dataclass(frozen=True)
class FeatureSchema:
    persp_mode: int = PERSP_DUAL_ASYM_SHARED  # 0=single, 1=dual_asym, 2=dual_asym_shared
    pyr_mode: int = 2                         # 0=none, 1=bits, 2=bits+sq
    cnt_mode: int = 2                         # 0=none, 1=therm, 2=therm+enemy_half
    quiet_mode: int = 0                       # 0=none, 1=therm8
    bucket_mode: int = BUCKET_NONE            # 0=none, 1=urgency4, 2=urgency8
    stm_out_split: bool = False               # only used when persp_mode == PERSP_SINGLE
    hl_mode: int = 0                          # 0=none, 1=half-line collinear occupancy (>=2, >=3)
    triad_mode: int = 0                       # 0=none, 1=exact 2-of-3 AP/GP/HP + 3-of-3 off-line (176)
    siege_mode: int = 0                       # 0=none, 1=exact Siege / near-Siege flags (12)

    @property
    def num_persp(self) -> int:
        return 1 if self.persp_mode == PERSP_SINGLE else 2

    @property
    def num_buckets(self) -> int:
        base = 1 if self.bucket_mode == BUCKET_NONE else (4 if self.bucket_mode == BUCKET_URGENCY4 else 8)
        if self.persp_mode == PERSP_SINGLE and self.stm_out_split:
            return base * 2
        return base

    def layout(self) -> Dict[str, int]:
        cur = 0
        lay: Dict[str, int] = {"base_piece_sq": cur}
        cur += (1 if self.persp_mode == PERSP_SINGLE else 2) * NUM_PIECES * NUM_SQUARES
        if self.persp_mode == PERSP_DUAL_ASYM_SHARED:
            lay["shape_sq_off"] = cur
            cur += 2 * 4 * NUM_SQUARES
            lay["val_rank_off"] = cur
            cur += 2 * 6 * RANKS
        if self.pyr_mode >= 1:
            lay["pyr_bits_off"] = cur
            cur += (1 if self.persp_mode == PERSP_SINGLE else 2) * TOTAL_PYR_LAYERS
        if self.pyr_mode >= 2:
            lay["pyr_sq_off"] = cur
            cur += (1 if self.persp_mode == PERSP_SINGLE else 2) * TOTAL_PYR_LAYERS * NUM_SQUARES
        if self.cnt_mode >= 1:
            lay["cap_bodies_off"] = cur
            cur += 2 * 7
            lay["cap_value_off"] = cur
            cur += 2 * 24
        if self.cnt_mode >= 2:
            lay["enemy_half_off"] = cur
            cur += 2 * 6
        if self.quiet_mode >= 1:
            lay["quiet_off"] = cur
            cur += 8
        if self.hl_mode >= 1:
            lay["hl_off"] = cur
            cur += 2 * 2 * 38
        if self.triad_mode >= 1:
            lay["triad_off"] = cur
            cur += 2 * 2 * 38 + 2 * 3 * 3 + 2 * 3  # 176
        if self.siege_mode >= 1:
            lay["siege_off"] = cur
            cur += 2 * 6  # 12
        lay["total"] = cur
        return lay

    @property
    def num_features(self) -> int:
        return self.layout()["total"]

    def short_name(self) -> str:
        pm = {0: "s", 1: "da", 2: "das"}[self.persp_mode]
        bm = {0: "b1", 1: "b4", 2: "b8"}[self.bucket_mode]
        st = "_stms" if (self.persp_mode == 0 and self.stm_out_split) else ""
        hl = f"_hl{self.hl_mode}" if self.hl_mode else ""
        tr = f"_tr{self.triad_mode}" if self.triad_mode else ""
        sg = f"_sg{self.siege_mode}" if self.siege_mode else ""
        return f"{pm}{st}_p{self.pyr_mode}_c{self.cnt_mode}_q{self.quiet_mode}{hl}{tr}{sg}_{bm}"


class GPUFeatureExtractor:
    """Vectorized CUDA/CPU sparse feature index builder matching engine/src/nnue.cpp."""

    def __init__(self, schema: FeatureSchema, device: torch.device):
        self.schema = schema
        self.lay = schema.layout()
        self.pad_idx = self.lay["total"]  # Dummy zero embedding row index
        self.device = device

        self.pid_arange = torch.arange(NUM_PIECES, device=device, dtype=torch.int64)
        self.piece_colors = torch.tensor(PIECE_COLORS, device=device, dtype=torch.int64)
        self.piece_shapes = torch.tensor(PIECE_SHAPES, device=device, dtype=torch.int64)
        self.piece_val_buckets = torch.tensor(value_bucket_np(PIECE_VALUES), device=device, dtype=torch.int64)

        w_lut, b_lut = build_pyr_total_lut()
        self.w_pyr_vb = torch.tensor(value_bucket_np(w_lut), device=device, dtype=torch.int64)
        self.b_pyr_vb = torch.tensor(value_bucket_np(b_lut), device=device, dtype=torch.int64)

        self.w_layer_bits = torch.arange(WHITE_PYR_LAYERS, device=device, dtype=torch.int64)
        self.b_layer_bits = torch.arange(BLACK_PYR_LAYERS, device=device, dtype=torch.int64)
        self.cb_thresh = torch.arange(1, 8, device=device, dtype=torch.int64)
        self.cv_thresh = torch.tensor(CAP_VAL_THRESHOLDS, device=device, dtype=torch.int64)
        self.eh_thresh = torch.arange(1, 7, device=device, dtype=torch.int64)
        self.q_thresh = torch.tensor(QUIET_THRESHOLDS, device=device, dtype=torch.int64)
        if schema.hl_mode >= 1:
            h0, h1 = build_half_line_mats()
            self.hl_mat_b = torch.tensor(h0, device=device, dtype=torch.float32)  # half=0: Black's enemy half
            self.hl_mat_w = torch.tensor(h1, device=device, dtype=torch.float32)  # half=1: White's enemy half
            self.hl_arange = torch.arange(38, device=device, dtype=torch.int64).unsqueeze(0)
        if schema.triad_mode >= 1 or schema.siege_mode >= 1:
            self.piece_vals = torch.tensor(PIECE_VALUES, device=device, dtype=torch.int64)
            self.w_pyr_val = torch.tensor(w_lut, device=device, dtype=torch.int64)
            self.b_pyr_val = torch.tensor(b_lut, device=device, dtype=torch.int64)
        if schema.triad_mode >= 1:
            self.triad_cands = torch.tensor(build_triad_cands_np(), device=device, dtype=torch.int64)
            ph0, ph1 = build_sq_pair_hl_np()
            self.sq_pair_hl_b = torch.tensor(ph0, device=device, dtype=torch.int64)
            self.sq_pair_hl_w = torch.tensor(ph1, device=device, dtype=torch.int64)
            pi_l, pj_l = [], []
            for i in range(24):
                for j in range(i + 1, 24):
                    pi_l.append(i)
                    pj_l.append(j)
            self.pair_i = torch.tensor(pi_l, device=device, dtype=torch.int64)
            self.pair_j = torch.tensor(pj_l, device=device, dtype=torch.int64)
            self.triad_hl_arange = torch.arange(38, device=device, dtype=torch.int64).unsqueeze(0)
            self.triad_g_arange = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
            self.triad_o_arange = torch.arange(3, device=device, dtype=torch.int64).unsqueeze(0)
        if schema.siege_mode >= 1:
            omat, ocnt = build_orth1_np()
            self.orth1_mat = torch.tensor(omat, device=device, dtype=torch.float32)
            self.orth1_cnt = torch.tensor(ocnt, device=device, dtype=torch.float32)
            self.siege_arange = torch.arange(6, device=device, dtype=torch.int64).unsqueeze(0)

        # Max active features per position per perspective
        max_f = 48
        if schema.persp_mode == PERSP_DUAL_ASYM_SHARED:
            max_f += 48 + 48
        if schema.pyr_mode >= 1:
            max_f += 11
        if schema.pyr_mode >= 2:
            max_f += 11
        if schema.cnt_mode >= 1:
            max_f += 14 + 48
        if schema.cnt_mode >= 2:
            max_f += 12
        if schema.quiet_mode >= 1:
            max_f += 8
        if schema.hl_mode >= 1:
            max_f += 2 * 2 * 38
        if schema.triad_mode >= 1:
            max_f += 176
        if schema.siege_mode >= 1:
            max_f += 12
        self.max_active = max_f

    @torch.no_grad()
    def extract_batch(
        self,
        sq: torch.Tensor,          # [B, 48] int64/uint8 (0..127 or 255)
        w_pm: torch.Tensor,        # [B] int64/uint8 (0..63)
        b_pm: torch.Tensor,        # [B] int64/uint8 (0..31)
        cb: torch.Tensor,          # [B, 2] int64/uint8
        cv: torch.Tensor,          # [B, 2] int64/int32
        qc: torch.Tensor,          # [B] int64/uint8
        stm: torch.Tensor,         # [B] int64/uint8
        persp: int,                # 0=WHITE, 1=BLACK
    ) -> torch.Tensor:
        """Return [B, max_active] int64 feature indices padded with self.pad_idx."""
        B = sq.shape[0]
        sq_l = sq.to(dtype=torch.int64)
        present = sq_l < NUM_SQUARES
        sq_safe = sq_l.clamp(0, NUM_SQUARES - 1)

        s = self.schema
        lay = self.lay
        is_single = s.persp_mode == PERSP_SINGLE
        p = 0 if is_single else persp
        rsq = sq_safe if (is_single or p == 0) else (sq_safe ^ 127)
        pad = self.pad_idx

        chunks = []

        # 1. Base piece-sq (48 slots)
        if is_single:
            enemy_piece = torch.zeros((1, NUM_PIECES), device=self.device, dtype=torch.int64)
        else:
            enemy_piece = (self.piece_colors != p).to(torch.int64).unsqueeze(0)
        base_idx = lay["base_piece_sq"] + (enemy_piece * NUM_PIECES + self.pid_arange.unsqueeze(0)) * NUM_SQUARES + rsq
        chunks.append(torch.where(present, base_idx, pad))

        # 2. Shared shape-sq & value-bucket-rank (dual_asym_shared)
        if s.persp_mode == PERSP_DUAL_ASYM_SHARED:
            sh_idx = lay["shape_sq_off"] + (enemy_piece * 4 + self.piece_shapes.unsqueeze(0)) * NUM_SQUARES + rsq
            chunks.append(torch.where(present, sh_idx, pad))

            vb = self.piece_val_buckets.unsqueeze(0).expand(B, -1).clone()
            vb[:, WHITE_PYR_PID] = self.w_pyr_vb[w_pm.to(torch.int64).clamp(0, 63)]
            vb[:, BLACK_PYR_PID] = self.b_pyr_vb[b_pm.to(torch.int64).clamp(0, 31)]
            vr_idx = lay["val_rank_off"] + (enemy_piece * 6 + vb) * RANKS + (rsq >> 3)
            chunks.append(torch.where(present, vr_idx, pad))

        # 3. Pyramid layer bits & layer-sq
        if s.pyr_mode >= 1:
            w_present = present[:, WHITE_PYR_PID:WHITE_PYR_PID + 1]
            b_present = present[:, BLACK_PYR_PID:BLACK_PYR_PID + 1]
            w_enemy = 0 if is_single else (0 if p == 0 else 1)
            b_enemy = 0 if is_single else (1 if p == 0 else 0)
            w_active = w_present & (((w_pm.to(torch.int64).unsqueeze(1) >> self.w_layer_bits.unsqueeze(0)) & 1) != 0)
            b_active = b_present & (((b_pm.to(torch.int64).unsqueeze(1) >> self.b_layer_bits.unsqueeze(0)) & 1) != 0)

            w_g = self.w_layer_bits.unsqueeze(0)
            b_g = WHITE_PYR_LAYERS + self.b_layer_bits.unsqueeze(0)
            w_fb = lay["pyr_bits_off"] + (w_enemy * TOTAL_PYR_LAYERS + w_g)
            b_fb = lay["pyr_bits_off"] + (b_enemy * TOTAL_PYR_LAYERS + b_g)
            chunks.append(torch.where(w_active, w_fb, pad))
            chunks.append(torch.where(b_active, b_fb, pad))

            if s.pyr_mode >= 2:
                w_rsq = rsq[:, WHITE_PYR_PID:WHITE_PYR_PID + 1]
                b_rsq = rsq[:, BLACK_PYR_PID:BLACK_PYR_PID + 1]
                w_fs = lay["pyr_sq_off"] + (w_enemy * TOTAL_PYR_LAYERS + w_g) * NUM_SQUARES + w_rsq
                b_fs = lay["pyr_sq_off"] + (b_enemy * TOTAL_PYR_LAYERS + b_g) * NUM_SQUARES + b_rsq
                chunks.append(torch.where(w_active, w_fs, pad))
                chunks.append(torch.where(b_active, b_fs, pad))

        # 4. Common Victory counters (thermometer)
        if s.cnt_mode >= 1:
            cb_l = cb.to(torch.int64)
            cv_l = cv.to(torch.int64)
            for c in range(2):
                e_c = c if is_single else (0 if c == p else 1)
                b_act = cb_l[:, c:c + 1] >= self.cb_thresh.unsqueeze(0)
                b_idx = lay["cap_bodies_off"] + e_c * 7 + (self.cb_thresh.unsqueeze(0) - 1)
                chunks.append(torch.where(b_act, b_idx, pad))
                v_act = cv_l[:, c:c + 1] >= self.cv_thresh.unsqueeze(0)
                v_idx = lay["cap_value_off"] + e_c * 24 + torch.arange(24, device=self.device).unsqueeze(0)
                chunks.append(torch.where(v_act, v_idx, pad))

        # 5. Enemy-half piece count thermometer
        if s.cnt_mode >= 2:
            w_eh = ((sq_l[:, :24] >= 64) & (sq_l[:, :24] < 128)).sum(dim=1, keepdim=True)
            b_eh = (sq_l[:, 24:] < 64).sum(dim=1, keepdim=True)
            for c, eh_c in ((0, w_eh), (1, b_eh)):
                e_c = c if is_single else (0 if c == p else 1)
                eh_act = eh_c >= self.eh_thresh.unsqueeze(0)
                eh_idx = lay["enemy_half_off"] + e_c * 6 + (self.eh_thresh.unsqueeze(0) - 1)
                chunks.append(torch.where(eh_act, eh_idx, pad))

        # 6. Quiet-clock thermometer
        if s.quiet_mode >= 1:
            q_act = qc.to(torch.int64).unsqueeze(1) >= self.q_thresh.unsqueeze(0)
            q_idx = lay["quiet_off"] + torch.arange(8, device=self.device).unsqueeze(0)
            chunks.append(torch.where(q_act, q_idx, pad))

        # 7. Half-line collinear occupancy (>=2, >=3) matching bitboard.cpp HALF_LINES[half][0..37]
        if s.hl_mode >= 1:
            oh_w = torch.zeros((B, 128), device=self.device, dtype=torch.float32)
            oh_w.scatter_add_(1, sq_safe[:, :24], present[:, :24].float())
            cw = oh_w @ self.hl_mat_w  # [B, 38]
            oh_b = torch.zeros((B, 128), device=self.device, dtype=torch.float32)
            oh_b.scatter_add_(1, sq_safe[:, 24:], present[:, 24:].float())
            cb_hl = oh_b @ self.hl_mat_b  # [B, 38]
            for c, cnt_c in ((0, cw), (1, cb_hl)):
                e_c = c if is_single else (0 if c == p else 1)
                off2 = lay["hl_off"] + (e_c * 2 + 0) * 38 + self.hl_arange
                off3 = lay["hl_off"] + (e_c * 2 + 1) * 38 + self.hl_arange
                chunks.append(torch.where(cnt_c >= 2.0, off2, pad))
                chunks.append(torch.where(cnt_c >= 3.0, off3, pad))

        # 8. Exact 2-of-3 AP/GP/HP triad threats & 3-of-3 off-line + Siege / near-Siege
        if s.triad_mode >= 1 or s.siege_mode >= 1:
            vals = self.piece_vals.unsqueeze(0).expand(B, -1).clone()
            vals[:, WHITE_PYR_PID] = self.w_pyr_val[w_pm.to(torch.int64).clamp(0, 63)]
            vals[:, BLACK_PYR_PID] = self.b_pyr_val[b_pm.to(torch.int64).clamp(0, 31)]
            vals = torch.where(present, vals, torch.zeros_like(vals))

        if s.triad_mode >= 1:
            triad_off = lay["triad_off"]
            for c in range(2):
                e_c = c if is_single else (0 if c == p else 1)
                sl = slice(0, 24) if c == 0 else slice(24, 48)
                sq_c = sq_safe[:, sl]
                pr_c = present[:, sl]
                vl_c = vals[:, sl]
                eh_c = pr_c & ((sq_c >= 64) if c == 0 else (sq_c < 64))
                pair_hl_tbl = self.sq_pair_hl_w if c == 0 else self.sq_pair_hl_b

                # Use scatter_add_ so duplicate piece values (e.g. two 81s) never overwrite True with False!
                alive_val_i = torch.zeros((B, 362), device=self.device, dtype=torch.int32)
                alive_val_i.scatter_add_(1, vl_c.clamp(0, 361), (pr_c & (vl_c > 0)).to(torch.int32))
                alive_val_i[:, 0] = 0
                alive_val = alive_val_i > 0

                eh_val_i = torch.zeros((B, 362), device=self.device, dtype=torch.int32)
                eh_val_i.scatter_add_(1, vl_c.clamp(0, 361), (eh_c & (vl_c > 0)).to(torch.int32))
                eh_val_i[:, 0] = 0
                eh_val = eh_val_i > 0

                s1 = sq_c[:, self.pair_i]
                s2 = sq_c[:, self.pair_j]
                v1 = vl_c[:, self.pair_i]
                v2 = vl_c[:, self.pair_j]
                both_eh = eh_c[:, self.pair_i] & eh_c[:, self.pair_j] & (v1 != v2) & (v1 > 0) & (v2 > 0)

                li = pair_hl_tbl[s1, s2]
                bi, pi_ = (both_eh & (li >= 0)).nonzero(as_tuple=True)
                line_live = torch.zeros((B, 38), device=self.device, dtype=torch.bool)
                line_eh = torch.zeros((B, 38), device=self.device, dtype=torch.bool)
                prog_live = torch.zeros((B, 3, 38), device=self.device, dtype=torch.bool)
                prog_eh = torch.zeros((B, 3), device=self.device, dtype=torch.bool)

                if bi.numel() > 0:
                    va = torch.minimum(v1[bi, pi_], v2[bi, pi_])
                    vb = torch.maximum(v1[bi, pi_], v2[bi, pi_])
                    l_idx = li[bi, pi_]
                    cands = self.triad_cands[va, vb]
                    al_hit = alive_val[bi.unsqueeze(1), cands].view(-1, 3, 3).any(dim=2)
                    eh_hit = eh_val[bi.unsqueeze(1), cands].view(-1, 3, 3).any(dim=2)
                    any_al = al_hit.any(dim=1)
                    any_eh = eh_hit.any(dim=1)
                    if any_al.any():
                        line_live[bi[any_al], l_idx[any_al]] = True
                    if any_eh.any():
                        line_eh[bi[any_eh], l_idx[any_eh]] = True
                    for pr in range(3):
                        m_l = al_hit[:, pr]
                        if m_l.any():
                            prog_live[bi[m_l], pr, l_idx[m_l]] = True
                        m_e = eh_hit[:, pr]
                        if m_e.any():
                            prog_eh[bi[m_e], pr] = True

                chunks.append(torch.where(line_live, triad_off + (e_c * 2 + 0) * 38 + self.triad_hl_arange, pad))
                chunks.append(torch.where(line_eh, triad_off + (e_c * 2 + 1) * 38 + self.triad_hl_arange, pad))

                lc = prog_live.sum(dim=2)
                g_mask = torch.cat([
                    (lc[:, 0] >= 1).unsqueeze(1), (lc[:, 0] >= 2).unsqueeze(1), prog_eh[:, 0].unsqueeze(1),
                    (lc[:, 1] >= 1).unsqueeze(1), (lc[:, 1] >= 2).unsqueeze(1), prog_eh[:, 1].unsqueeze(1),
                    (lc[:, 2] >= 1).unsqueeze(1), (lc[:, 2] >= 2).unsqueeze(1), prog_eh[:, 2].unsqueeze(1),
                ], dim=1)
                chunks.append(torch.where(g_mask, triad_off + 152 + e_c * 9 + self.triad_g_arange, pad))

                off3 = torch.zeros((B, 3), device=self.device, dtype=torch.bool)
                bi2, pi2 = both_eh.nonzero(as_tuple=True)
                if bi2.numel() > 0:
                    va2 = torch.minimum(v1[bi2, pi2], v2[bi2, pi2])
                    vb2 = torch.maximum(v1[bi2, pi2], v2[bi2, pi2])
                    cands2 = self.triad_cands[va2, vb2]
                    eh2 = eh_val[bi2.unsqueeze(1), cands2].view(-1, 3, 3).any(dim=2)
                    for pr in range(3):
                        m2 = eh2[:, pr]
                        if m2.any():
                            off3[bi2[m2], pr] = True
                chunks.append(torch.where(off3, triad_off + 170 + e_c * 3 + self.triad_o_arange, pad))

        if s.siege_mode >= 1:
            siege_off = lay["siege_off"]
            occ_c = []
            for c in range(2):
                sl = slice(0, 24) if c == 0 else slice(24, 48)
                oh = torch.zeros((B, 128), device=self.device, dtype=torch.float32)
                oh.scatter_add_(1, sq_safe[:, sl], present[:, sl].float())
                occ_c.append(oh)
            for c in range(2):
                e_c = c if is_single else (0 if c == p else 1)
                sl = slice(0, 24) if c == 0 else slice(24, 48)
                sq_c = sq_safe[:, sl]
                pr_c = present[:, sl]
                vl_c = vals[:, sl]
                oadj = (occ_c[c ^ 1] @ self.orth1_mat).gather(1, sq_c)
                adj = self.orth1_cnt[sq_c]
                is_s = pr_c & (oadj == adj)
                is_n = pr_c & (oadj == (adj - 1.0))
                is_big = vl_c >= 64
                ns = is_s.sum(dim=1)
                nn = is_n.sum(dim=1)
                s_mask = torch.stack([
                    ns >= 1, ns >= 2, (is_s & is_big).any(dim=1),
                    nn >= 1, nn >= 2, (is_n & is_big).any(dim=1),
                ], dim=1)
                chunks.append(torch.where(s_mask, siege_off + e_c * 6 + self.siege_arange, pad))

        return torch.cat(chunks, dim=1)

    @torch.no_grad()
    def select_buckets(
        self,
        sq: torch.Tensor,
        cb: torch.Tensor,
        cv: torch.Tensor,
        stm: torch.Tensor,
    ) -> torch.Tensor:
        B = sq.shape[0]
        s = self.schema
        if s.bucket_mode == BUCKET_NONE:
            base = torch.zeros(B, device=self.device, dtype=torch.int64)
        else:
            max_b = torch.maximum(cb[:, 0], cb[:, 1]).to(torch.int64)
            max_v = torch.maximum(cv[:, 0], cv[:, 1]).to(torch.int64)
            base = torch.zeros(B, device=self.device, dtype=torch.int64)
            base = torch.where((max_b >= 2) | (max_v >= 100), torch.tensor(1, device=self.device), base)
            base = torch.where((max_b >= 4) | (max_v >= 220), torch.tensor(2, device=self.device), base)
            base = torch.where((max_b >= 6) | (max_v >= 360), torch.tensor(3, device=self.device), base)
            if s.bucket_mode == BUCKET_URGENCY8:
                sq_l = sq.to(torch.int64)
                w_eh = ((sq_l[:, :24] >= 64) & (sq_l[:, :24] < 128)).sum(dim=1)
                b_eh = (sq_l[:, 24:] < 64).sum(dim=1)
                eh_max = torch.maximum(w_eh, b_eh)
                base = torch.where(eh_max >= 3, base + 4, base)
        if s.persp_mode == PERSP_SINGLE and s.stm_out_split:
            base = stm.to(torch.int64) * (s.num_buckets // 2) + base
        return base


def extract_features_single_np(schema: FeatureSchema, rec) -> Tuple[np.ndarray, np.ndarray | None]:
    """Reference CPU NumPy feature extractor for parity checks vs engine/src/nnue.cpp."""
    ext = GPUFeatureExtractor(schema, torch.device("cpu"))
    sq = torch.tensor(rec["sq"][None, :], dtype=torch.int64)
    w_pm = torch.tensor([int(rec["w_pyr_mask"])], dtype=torch.int64)
    b_pm = torch.tensor([int(rec["b_pyr_mask"])], dtype=torch.int64)
    cb = torch.tensor(rec["cap_bodies"][None, :], dtype=torch.int64)
    cv = torch.tensor(rec["cap_value"][None, :], dtype=torch.int64)
    qc = torch.tensor([int(rec["quiet_clock"])], dtype=torch.int64)
    stm = torch.tensor([int(rec["stm"])], dtype=torch.int64)
    f0 = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 0)[0].numpy()
    f0 = np.sort(f0[f0 < ext.pad_idx])
    if schema.num_persp == 1:
        return f0, None
    f1 = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 1)[0].numpy()
    f1 = np.sort(f1[f1 < ext.pad_idx])
    return f0, f1
