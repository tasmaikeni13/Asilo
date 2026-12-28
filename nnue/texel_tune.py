"""GPU Texel tuner for exact Rithmomachia classical EvalParams (strict game-ID split).

Reads .tbin emitted by nnue/texel_extract.exe, fits optimal logistic scale K on TRAIN ONLY,
optimizes all 47 classical weights with monotonicity/sanity constraints + gentle L2 anchor,
and exports:
  - nnue/texel_params.txt (loadable directly via engine/src/eval_params.h load_eval_params_file)
  - nnue/texel_params.json (before/after train/val metrics, K, exact delta table)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_LIN_FEATS = 38

SAMPLE_DTYPE = np.dtype(
    [
        ("game_id", "<u4"),
        ("score_stm_cp", "<i2"),
        ("wdl_stm_x2", "u1"),
        ("pad", "u1"),
        ("const_bias", "<f4"),
        ("lin", "<f4", (NUM_LIN_FEATS,)),
        (
            "thr",
            [
                ("active", "u1"),
                ("b_from", "u1"),
                ("b_to", "u1"),
                ("pyr_hit", "u1"),
                ("g_from", "<u2"),
                ("g_to", "<u2"),
            ],
            (4,),
        ),
    ],
    align=False,
)

TRIAD_DTYPE = np.dtype(
    [
        ("sample_idx", "<u4"),
        ("sign", "i1"),
        ("counts", "u1", (6,)),
        ("pad", "u1"),
    ],
    align=False,
)
assert TRIAD_DTYPE.itemsize == 12

# Exact untouched ORIG_EVAL_PARAMS from engine/src/eval_params.h
ORIG = {
    "body_score_1": 140.0,
    "body_score_2": 300.0,
    "body_score_3": 490.0,
    "body_score_4": 720.0,
    "body_score_5": 1000.0,
    "body_score_6": 1380.0,
    "body_score_7": 1950.0,
    "goods_lin_x100": 300.0,
    "goods_quad_num": 100.0,
    "vers_le12": 26.0,
    "vers_le25": 19.0,
    "vers_le49": 14.0,
    "vers_le81": 10.0,
    "vers_gt81": 4.0,
    "circle_val": 60.0,
    "triangle_val": 90.0,
    "square_val": 105.0,
    "ws153_val": 150.0,
    "pyr_base": 145.0,
    "pyr_layer_scale": 110.0,
    "pyr_shape_bonus": 48.0,
    "pyr_black_fortress": 45.0,
    "eh_base": 46.0,
    "eh_vers_mult": 3.0,
    "eh_adv_mult": 4.0,
    "home_adv_vers_num": 100.0,
    "triad_ap_ext": 240.0,
    "triad_ap_mid": 260.0,
    "triad_gp_ext": 220.0,
    "triad_gp_mid": 230.0,
    "triad_hp_ext": 200.0,
    "triad_hp_mid": 210.0,
    "triad_pair_cap": 360.0,
    "siege_penalty": 220.0,
    "lib1_penalty": 40.0,
    "edge_adj_penalty": 10.0,
    "big_corner_penalty": 36.0,
    "big_edge_penalty": 14.0,
    "pyr_hit_bonus": 40.0,
    "hang_att_max_pct": 90.0,
    "hang_att_sec_pct": 25.0,
    "hang_def_max_pct": 25.0,
    "hang_def_sec_pct": 50.0,
    "center_inner": 8.0,
    "center_mid": 4.0,
    "mob_weight": 3.0,
    "tempo": 18.0,
}

PARAM_KEYS = list(ORIG.keys())


def load_tbin(path: str):
    p = Path(path)
    with p.open("rb") as f:
        hdr = f.read(32)
        magic, ver, n_samp, n_tri, n_lin, _, _, _ = struct.unpack("<4sIIIIIII", hdr)
        assert magic == b"TXEL" and ver == 1 and n_lin == NUM_LIN_FEATS
        samples = np.fromfile(f, dtype=SAMPLE_DTYPE, count=n_samp)
        triads = np.fromfile(f, dtype=TRIAD_DTYPE, count=n_tri)
    return samples, triads


class EvalParamModule(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        init = torch.tensor([ORIG[k] for k in PARAM_KEYS], dtype=torch.float32, device=device)
        self.register_buffer("orig", init.clone())
        # Optimize relative delta scaled by max(10, |orig|) so AdamW treats all scales evenly
        self.register_buffer("scale", torch.clamp(init.abs(), min=10.0))
        self.delta = nn.Parameter(torch.zeros_like(init))

    def get_params(self) -> torch.Tensor:
        return self.orig + self.delta * self.scale

    @torch.no_grad()
    def project_constraints(self) -> None:
        p = self.get_params()
        # Bounds for numerical sanity & Rithmomachia semantics
        bounds = {
            "body_score_1": (20, 600),
            "body_score_2": (60, 1200),
            "body_score_3": (120, 1800),
            "body_score_4": (200, 2600),
            "body_score_5": (300, 4000),
            "body_score_6": (450, 6000),
            "body_score_7": (650, 10000),
            "goods_lin_x100": (20, 1200),
            "goods_quad_num": (0, 600),
            "vers_le12": (0, 80),
            "vers_le25": (0, 80),
            "vers_le49": (0, 80),
            "vers_le81": (0, 80),
            "vers_gt81": (0, 60),
            "circle_val": (10, 250),
            "triangle_val": (15, 300),
            "square_val": (20, 350),
            "ws153_val": (25, 450),
            "pyr_base": (20, 450),
            "pyr_layer_scale": (0, 400),
            "pyr_shape_bonus": (0, 200),
            "pyr_black_fortress": (0, 250),
            "eh_base": (0, 250),
            "eh_vers_mult": (0, 15),
            "eh_adv_mult": (-10, 40),
            "home_adv_vers_num": (0, 500),
            "triad_ap_ext": (0, 1200),
            "triad_ap_mid": (0, 1200),
            "triad_gp_ext": (0, 1200),
            "triad_gp_mid": (0, 1200),
            "triad_hp_ext": (0, 1200),
            "triad_hp_mid": (0, 1200),
            "triad_pair_cap": (50, 1800),
            "siege_penalty": (0, 1200),
            "lib1_penalty": (0, 300),
            "edge_adj_penalty": (0, 120),
            "big_corner_penalty": (0, 300),
            "big_edge_penalty": (0, 200),
            "pyr_hit_bonus": (0, 400),
            "hang_att_max_pct": (10, 100),
            "hang_att_sec_pct": (0, 100),
            "hang_def_max_pct": (0, 100),
            "hang_def_sec_pct": (0, 100),
            "center_inner": (-10, 60),
            "center_mid": (-10, 40),
            "mob_weight": (0, 30),
            "tempo": (-30, 120),
        }
        for i, k in enumerate(PARAM_KEYS):
            lo, hi = bounds[k]
            p[i].clamp_(lo, hi)
        # Keep body_score strictly non-decreasing
        for i in range(1, 7):
            if p[i] < p[i - 1] + 20.0:
                p[i] = p[i - 1] + 20.0
        self.delta.copy_((p - self.orig) / self.scale)

    def forward_eval(
        self,
        const_bias: torch.Tensor,
        lin: torch.Tensor,
        thr_active: torch.Tensor,
        thr_b_from: torch.Tensor,
        thr_b_to: torch.Tensor,
        thr_g_from: torch.Tensor,
        thr_g_to: torch.Tensor,
        thr_pyr: torch.Tensor,
        tri_idx: torch.Tensor | None,
        tri_sign: torch.Tensor | None,
        tri_cnt: torch.Tensor | None,
    ) -> torch.Tensor:
        p = self.get_params()
        N = lin.shape[0]
        # Construct linear weight vector matching NUM_LIN_FEATS
        w = torch.zeros(NUM_LIN_FEATS, device=lin.device, dtype=lin.dtype)
        w[0:7] = p[0:7]          # body_score_1..7
        w[7] = p[7]              # goods_lin_x100
        w[8] = p[8]              # goods_quad_num
        vers = p[9:14]           # le12..gt81
        eh_vers_mult = p[23]
        home_adv_num = p[25]
        w[9:14] = vers * eh_vers_mult
        w[14:19] = vers * home_adv_num
        w[19] = p[14]            # circle
        w[20] = p[15]            # triangle
        w[21] = p[16]            # square
        w[22] = p[17]            # ws153
        w[23] = p[18]            # pyr_base
        w[24] = p[19]            # pyr_layer_scale
        w[25] = p[20]            # pyr_shape_bonus
        w[26] = p[21]            # pyr_black_fortress
        w[27] = p[22]            # eh_base
        w[28] = p[24]            # eh_adv_mult
        w[29] = p[33]            # siege
        w[30] = p[34]            # lib1
        w[31] = p[35]            # edge_adj
        w[32] = p[36]            # big_corner
        w[33] = p[37]            # big_edge
        w[34] = p[43]            # center_inner
        w[35] = p[44]            # center_mid
        w[36] = p[45]            # mob_weight
        w[37] = p[46]            # tempo

        score = const_bias + lin @ w

        # Exact triad pairs (sparse scatter_add)
        if tri_idx is not None and tri_idx.numel() > 0:
            tw = p[26:32]  # ap_ext..hp_mid
            cap = p[32]
            raw_b = (tri_cnt @ tw).clamp(max=cap) * tri_sign
            score = score.clone()
            score.index_add_(0, tri_idx, raw_b)

        # Exact hanging/siege term with body/goods/pyr_hit gradients
        body_tbl = torch.cat([
            torch.zeros(1, device=lin.device),
            p[0:7],
            torch.full((1,), 25000.0, device=lin.device),
        ])

        def goods_fn(g: torch.Tensor) -> torch.Tensor:
            raw = (g * p[7]) / 100.0 + (g * g * p[8]) / 14000.0
            raw = raw.clamp(0.0, 24999.0)
            return torch.where(g >= 500.0, torch.full_like(g, 25000.0), raw)

        db = body_tbl[thr_b_to] - body_tbl[thr_b_from]
        dg = goods_fn(thr_g_to) - goods_fn(thr_g_from)
        tg = (db + dg + thr_pyr * p[38]).clamp(max=25000.0) * thr_active
        # 0,1: defender=stm (attacker=opp != stm -> eval.cpp else branch: hang_def_*_pct p[41], p[42])
        # 2,3: defender=opp (attacker=stm == side_to_move -> eval.cpp if branch: hang_att_*_pct p[39], p[40])
        stm_pen = (tg[:, 0] * p[41] + tg[:, 1] * p[42]) * 0.01
        opp_pen = (tg[:, 2] * p[39] + tg[:, 3] * p[40]) * 0.01
        return (score - stm_pen + opp_pen).clamp(-29700.0, 29700.0)

    def to_dict(self) -> dict[str, int]:
        vals = self.get_params().detach().cpu().numpy()
        d = {k: int(round(float(vals[i]))) for i, k in enumerate(PARAM_KEYS)}
        for i in range(2, 8):
            if d[f"body_score_{i}"] < d[f"body_score_{i-1}"] + 10:
                d[f"body_score_{i}"] = d[f"body_score_{i-1}"] + 10
        return d


def fit_best_k(eval_cp: torch.Tensor, target: torch.Tensor) -> float:
    lo, hi = 100.0, 6000.0
    for _ in range(45):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        l1 = F.binary_cross_entropy_with_logits(eval_cp / m1, target).item()
        l2 = F.binary_cross_entropy_with_logits(eval_cp / m2, target).item()
        if l1 < l2:
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    mask = (y_true == 0.0) | (y_true == 1.0)
    y = y_true[mask]
    s = y_score[mask]
    n_pos = int((y == 1.0).sum())
    n_neg = int((y == 0.0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    return float((ranks[y == 1.0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def remap_triads(triads: np.ndarray, idx_set: np.ndarray, total_samples: int):
    lut = np.full(total_samples, -1, dtype=np.int64)
    lut[idx_set] = np.arange(len(idx_set), dtype=np.int64)
    mapped = lut[triads["sample_idx"]]
    keep = mapped >= 0
    return (
        mapped[keep],
        triads["sign"][keep].astype(np.float32),
        triads["counts"][keep].astype(np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help=".tbin from texel_extract.exe")
    ap.add_argument("--split-json", default=None)
    ap.add_argument("--lambda-wdl", type=float, default=0.5, help="Blend weight on game WDL vs search score sigmoid")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--l2", type=float, default=2e-4, help="L2 anchor regularization toward ORIG_EVAL_PARAMS")
    ap.add_argument("--out-txt", default="nnue/texel_params.txt")
    ap.add_argument("--out-json", default="nnue/texel_params.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples, triads = load_tbin(args.data)
    gids = samples["game_id"]
    unique_gids = np.unique(gids)
    if args.split_json and Path(args.split_json).exists():
        val_set = np.array(sorted(set(json.loads(Path(args.split_json).read_text())["val_game_ids"])), dtype=np.uint32)
    else:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(unique_gids)
        val_set = np.sort(perm[: max(1, int(round(len(unique_gids) * 0.10)))])

    val_mask = np.isin(gids, val_set)
    tr_idx = np.nonzero(~val_mask)[0]
    va_idx = np.nonzero(val_mask)[0]
    assert np.intersect1d(np.unique(gids[tr_idx]), np.unique(gids[va_idx])).size == 0

    def pack(indices: np.ndarray):
        sub = samples[indices]
        ti, ts, tc = remap_triads(triads, indices, len(samples))
        return {
            "cb": torch.from_numpy(sub["const_bias"]).to(device),
            "lin": torch.from_numpy(sub["lin"]).to(device),
            "ta": torch.from_numpy(sub["thr"]["active"].astype(np.float32)).to(device),
            "bf": torch.from_numpy(sub["thr"]["b_from"].astype(np.int64)).to(device),
            "bt": torch.from_numpy(sub["thr"]["b_to"].astype(np.int64)).to(device),
            "gf": torch.from_numpy(sub["thr"]["g_from"].astype(np.float32)).to(device),
            "gt": torch.from_numpy(sub["thr"]["g_to"].astype(np.float32)).to(device),
            "tp": torch.from_numpy(sub["thr"]["pyr_hit"].astype(np.float32)).to(device),
            "ti": torch.from_numpy(ti).to(device),
            "ts": torch.from_numpy(ts).to(device),
            "tc": torch.from_numpy(tc).to(device),
            "wdl": torch.from_numpy(sub["wdl_stm_x2"].astype(np.float32) * 0.5).to(device),
            "score": torch.from_numpy(sub["score_stm_cp"].astype(np.float32)).to(device),
        }

    tr = pack(tr_idx)
    va = pack(va_idx)

    mod = EvalParamModule(device)

    def forward_set(d):
        return mod.forward_eval(d["cb"], d["lin"], d["ta"], d["bf"], d["bt"], d["gf"], d["gt"], d["tp"], d["ti"], d["ts"], d["tc"])

    with torch.no_grad():
        ev_tr0 = forward_set(tr)
        ev_va0 = forward_set(va)
        k_orig = fit_best_k(ev_tr0, tr["wdl"])
        tgt_tr = args.lambda_wdl * tr["wdl"] + (1.0 - args.lambda_wdl) * torch.sigmoid(tr["score"] / k_orig)
        tgt_va = args.lambda_wdl * va["wdl"] + (1.0 - args.lambda_wdl) * torch.sigmoid(va["score"] / k_orig)
        # Re-fit K on blended target strictly on train
        k_fit = fit_best_k(ev_tr0, tgt_tr)
        tgt_tr = args.lambda_wdl * tr["wdl"] + (1.0 - args.lambda_wdl) * torch.sigmoid(tr["score"] / k_fit)
        tgt_va = args.lambda_wdl * va["wdl"] + (1.0 - args.lambda_wdl) * torch.sigmoid(va["score"] / k_fit)

        def metrics(ev, d, tgt, k):
            bce_t = F.binary_cross_entropy_with_logits(ev / k, tgt).item()
            bce_w = F.binary_cross_entropy_with_logits(ev / k, d["wdl"]).item()
            mse_w = F.mse_loss(torch.sigmoid(ev / k), d["wdl"]).item()
            mae_s = (ev - d["score"]).abs().mean().item()
            auc_w = roc_auc_fast(d["wdl"].cpu().numpy(), ev.cpu().numpy())
            return {"bce_tgt": bce_t, "bce_wdl": bce_w, "mse_wdl": mse_w, "mae_search_cp": mae_s, "auc_wdl": auc_w}

        before_tr = metrics(ev_tr0, tr, tgt_tr, k_fit)
        before_va = metrics(ev_va0, va, tgt_va, k_fit)

    print(
        f"Texel split: train={len(tr_idx):,} ({len(np.unique(gids[tr_idx]))} games), "
        f"val={len(va_idx):,} ({len(np.unique(gids[va_idx]))} games), 0 overlap, device={device}"
    )
    print(f"Optimal K (train-only) = {k_fit:.2f} | lam_wdl={args.lambda_wdl}")
    print(f"BEFORE | tr_bce={before_tr['bce_tgt']:.6f} va_bce={before_va['bce_tgt']:.6f} va_wdl_bce={before_va['bce_wdl']:.6f} va_wdl_mse={before_va['mse_wdl']:.6f} va_auc={before_va['auc_wdl']:.4f}")

    opt = torch.optim.AdamW([mod.delta], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)
    best_va_loss = before_va["bce_tgt"]
    best_delta = mod.delta.detach().clone()

    for step in range(1, args.steps + 1):
        ev = forward_set(tr)
        bce = F.binary_cross_entropy_with_logits(ev / k_fit, tgt_tr)
        reg = args.l2 * (mod.delta * mod.delta).mean()
        loss = bce + reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([mod.delta], 2.0)
        opt.step()
        sched.step()
        mod.project_constraints()

        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                m_va = metrics(forward_set(va), va, tgt_va, k_fit)
                if m_va["bce_tgt"] < best_va_loss:
                    best_va_loss = m_va["bce_tgt"]
                    best_delta = mod.delta.detach().clone()
                print(
                    f"  step {step:4d}/{args.steps} | tr={bce.item():.6f} "
                    f"va_bce={m_va['bce_tgt']:.6f} va_wdl_bce={m_va['bce_wdl']:.6f} "
                    f"va_wdl_mse={m_va['mse_wdl']:.6f} va_auc={m_va['auc_wdl']:.4f}"
                )

    with torch.no_grad():
        mod.delta.copy_(best_delta)
        after_tr = metrics(forward_set(tr), tr, tgt_tr, k_fit)
        after_va = metrics(forward_set(va), va, tgt_va, k_fit)
        # Also re-fit K strictly on train for tuned params (reported separately for honesty)
        k_after = fit_best_k(forward_set(tr), tr["wdl"])
        after_va_kopt = metrics(forward_set(va), va, tgt_va, k_after)

    tuned = mod.to_dict()
    txt_lines = [f"{k} = {tuned[k]}" for k in PARAM_KEYS]
    Path(args.out_txt).write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    out_meta = {
        "data": args.data,
        "elapsed_s": time.perf_counter() - t0,
        "lambda_wdl": args.lambda_wdl,
        "l2": args.l2,
        "k_train_fit_orig": k_fit,
        "k_train_fit_tuned_wdl": k_after,
        "split": {
            "train_positions": int(len(tr_idx)),
            "val_positions": int(len(va_idx)),
            "train_games": int(len(np.unique(gids[tr_idx]))),
            "val_games": int(len(np.unique(gids[va_idx]))),
            "overlap_games": 0,
        },
        "before_train": before_tr,
        "before_val": before_va,
        "after_train_same_k": after_tr,
        "after_val_same_k": after_va,
        "after_val_kopt_wdl": after_va_kopt,
        "orig_params": {k: int(ORIG[k]) for k in PARAM_KEYS},
        "tuned_params": tuned,
        "deltas": {k: tuned[k] - int(ORIG[k]) for k in PARAM_KEYS},
    }
    Path(args.out_json).write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"AFTER (same K={k_fit:.2f}) | tr_bce={after_tr['bce_tgt']:.6f} va_bce={after_va['bce_tgt']:.6f} va_wdl_bce={after_va['bce_wdl']:.6f} va_wdl_mse={after_va['mse_wdl']:.6f} va_auc={after_va['auc_wdl']:.4f}")
    print(f"Saved -> {args.out_txt} & {args.out_json} in {out_meta['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
