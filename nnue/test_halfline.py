"""Quick ablation on Stage A testing Rithmomachia-native geometry features (HALF_LINES + distinct values + exact AP/GP/HP pairs!).

Uses texel_v1.rbin (389k pos) and strict game-ID split. Pure PyTorch diagnostic before touching nnue.cpp.
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import (
    ACT_PAIRWISE,
    ACT_SCRELU,
    BUCKET_NONE,
    FeatureSchema,
    GPUFeatureExtractor,
    PERSP_DUAL_ASYM_SHARED,
    PIECE_VALUES,
    build_pyr_total_lut,
)
from model import RithNNUE
from rbin_loader import filter_positions, game_id_train_val_split, load_rbin, stm_targets
from train import evaluate_split, pack_tensors_to_device, roc_auc_fast


def build_half_line_matrix():
    """Exact match to engine/src/bitboard.cpp HALF_LINES[half][38] geometry: [128, 38] binary."""
    # For each half (0=ranks 0..7, 1=ranks 8..15), list all lines of len >= 3
    mats = []
    for half in (0, 1):
        r0 = 0 if half == 0 else 8
        lines = []
        for r in range(r0, r0 + 8):
            lines.append([r * 8 + f for f in range(8)])
        for f in range(8):
            lines.append([r * 8 + f for r in range(r0, r0 + 8)])
        # Main diags (r - f = const, len >= 3)
        for d in range(r0 - 7, r0 + 8):
            sqs = [r * 8 + (r - d) for r in range(r0, r0 + 8) if 0 <= r - d < 8]
            if len(sqs) >= 3:
                lines.append(sqs)
        # Anti diags (r + f = const, len >= 3)
        for s in range(r0, r0 + 15):
            sqs = [r * 8 + (s - r) for r in range(r0, r0 + 8) if 0 <= s - r < 8]
            if len(sqs) >= 3:
                lines.append(sqs)
        mat = np.zeros((128, len(lines)), dtype=np.float32)
        for li, sqs in enumerate(lines):
            for sq in sqs:
                mat[sq, li] = 1.0
        mats.append((mat, lines))
    return mats


def compute_exact_prog_features_cpu(recs: np.ndarray) -> np.ndarray:
    """Compute compact Rithmomachia Proper-Race summary per side [N, 12]:
    For each side c in (W, B):
      0: count_on_enemy_half / 6
      1: max_collinear_line_count / 4
      2: num_lines_with_2plus_pieces / 4
      3: num_lines_with_2plus_distinct_vals / 4
      4: num_completable_triad_pairs (AP/GP/HP with alive 3rd piece!) / 4
      5: has_any_completable_triad (0/1)
    """
    N = len(recs)
    mats = build_half_line_matrix()
    w_lut, b_lut = build_pyr_total_lut()
    # Precompute completable third values for every pair (a,b) in 1..361? Easy cache dict!
    triad_cache = {}

    def completions(a: int, b: int):
        key = (a, b)
        res = triad_cache.get(key)
        if res is not None:
            return res
        out = []
        d = b - a
        if b + d <= 361: out.append(b + d)
        if a - d >= 1: out.append(a - d)
        if ((a + b) & 1) == 0:
            mid = (a + b) >> 1
            if a < mid < b: out.append(mid)
        bb = b * b
        if bb % a == 0:
            v = bb // a
            if b < v <= 361: out.append(v)
        aa = a * a
        if aa % b == 0:
            v = aa // b
            if 1 <= v < a: out.append(v)
        p = a * b
        r = math.isqrt(p)
        if r * r == p and a < r < b:
            out.append(r)
        den1 = 2 * a - b
        if den1 > 0 and p % den1 == 0:
            v = p // den1
            if 1 <= v <= 361 and v != a and v != b: out.append(v)
        den2 = 2 * b - a
        if den2 > 0 and p % den2 == 0:
            v = p // den2
            if 1 <= v <= 361 and v != a and v != b: out.append(v)
        if (2 * p) % (a + b) == 0:
            v = (2 * p) // (a + b)
            if a < v < b: out.append(v)
        res = tuple(set(out))
        triad_cache[key] = res
        return res

    feats = np.zeros((N, 2, 6), dtype=np.float32)
    sq_all = recs["sq"]
    wp_all = recs["w_pyr_mask"]
    bp_all = recs["b_pyr_mask"]

    for i in range(N):
        sq_row = sq_all[i]
        for c in (0, 1):
            p_start, p_end = (0, 24) if c == 0 else (24, 48)
            half = 1 if c == 0 else 0
            _, lines = mats[half]
            eh_vals = {}
            alive_vals = set()
            for pid in range(p_start, p_end):
                s = int(sq_row[pid])
                if s >= 128:
                    continue
                if pid == 13:
                    v = int(w_lut[wp_all[i] & 63])
                elif pid == 43:
                    v = int(b_lut[bp_all[i] & 31])
                else:
                    v = int(PIECE_VALUES[pid])
                if v > 0:
                    alive_vals.add(v)
                if (half == 1 and s >= 64) or (half == 0 and s < 64):
                    eh_vals[s] = v
            n_eh = len(eh_vals)
            feats[i, c, 0] = min(8, n_eh) / 6.0
            if n_eh < 2:
                continue
            max_cnt = 0
            n_2p = 0
            n_2d = 0
            n_comp = 0
            eh_sqs = set(eh_vals.keys())
            for ln in lines:
                on = [eh_vals[s] for s in ln if s in eh_sqs]
                if not on:
                    continue
                if len(on) > max_cnt:
                    max_cnt = len(on)
                if len(on) >= 2:
                    n_2p += 1
                    uvals = sorted(set(v for v in on if v > 0))
                    if len(uvals) >= 2:
                        n_2d += 1
                        for a_idx in range(len(uvals)):
                            for b_idx in range(a_idx + 1, len(uvals)):
                                cs = completions(uvals[a_idx], uvals[b_idx])
                                if any(v in alive_vals for v in cs):
                                    n_comp += 1
            feats[i, c, 1] = min(4, max_cnt) / 4.0
            feats[i, c, 2] = min(4, n_2p) / 4.0
            feats[i, c, 3] = min(4, n_2d) / 4.0
            feats[i, c, 4] = min(6, n_comp) / 4.0
            feats[i, c, 5] = 1.0 if n_comp > 0 else 0.0
    return feats


def main() -> None:
    torch.set_num_threads(1)
    dev = torch.device("cuda")
    hdr, recs = load_rbin("nnue/data/texel_v1.rbin")
    tr_idx, va_idx, _ = game_id_train_val_split(recs, split_json="nnue/data/texel_v1.split.json")
    km = filter_positions(recs, drop_rand_opening=True, drop_mate_scores=True)
    tr_idx, va_idx = tr_idx[km[tr_idx]], va_idx[km[va_idx]]
    sc, wdl = stm_targets(hdr, recs)

    t0 = time.perf_counter()
    pf_tr = compute_exact_prog_features_cpu(recs[tr_idx])
    pf_va = compute_exact_prog_features_cpu(recs[va_idx])
    print(f"Computed exact prog features in {time.perf_counter()-t0:.1f}s (nonzero triad pairs tr={(pf_tr[:,:,4]>0).mean():.3f})")

    tr = pack_tensors_to_device(recs[tr_idx], sc[tr_idx], wdl[tr_idx], dev)
    va = pack_tensors_to_device(recs[va_idx], sc[va_idx], wdl[va_idx], dev)
    tr_pf = torch.from_numpy(pf_tr).to(dev)
    va_pf = torch.from_numpy(pf_va).to(dev)

    # Build half-line count extractor on GPU (pure geometry, zero AP/GP/HP math!)
    hl_mats = build_half_line_matrix()
    w_hl_mat = torch.from_numpy(hl_mats[1][0]).to(dev)  # [128, 38] White attacks Black half
    b_hl_mat = torch.from_numpy(hl_mats[0][0]).to(dev)  # [128, 38] Black attacks White half

    def run_variant(name: str, mode: str, lam: float = 1.0, K: float = 1200.0):
        torch.manual_seed(42)
        schema = FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE)
        ext = GPUFeatureExtractor(schema, dev)
        base = RithNNUE(schema, 256, ACT_PAIRWISE, scale_cp=400).to(dev)
        extra_dim = 0
        if mode == "hl_geom":
            extra_dim = 2 * 38 * 2  # (stm/nstm, line, >=2/>=3)
        elif mode == "prog_summary":
            extra_dim = 12  # [stm_6, nstm_6]
        elif mode == "both":
            extra_dim = 2 * 38 * 2 + 12

        aux_fc = nn.Linear(extra_dim, 1).to(dev) if extra_dim > 0 else None
        if aux_fc is not None:
            nn.init.zeros_(aux_fc.weight)
            nn.init.zeros_(aux_fc.bias)
        params = list(base.parameters()) + (list(aux_fc.parameters()) if aux_fc else [])
        opt = torch.optim.AdamW([
            {"params": [base.ft_weight, base.ft_bias], "weight_decay": 0.0},
            {"params": [base.out_weight, base.out_bias] + (list(aux_fc.parameters()) if aux_fc else []), "weight_decay": 1e-2},
        ], lr=3e-4, fused=True)
        N = len(tr_idx)
        bs = 4096
        inv_k = 400.0 / K

        def get_extra(data_d, pf_t, bi):
            sq = data_d["sq"][bi].to(torch.int64)
            stm = data_d["stm"][bi].to(torch.int64)
            if extra_dim == 0:
                return None
            parts = []
            if mode in ("hl_geom", "both"):
                # Count pieces per half-line via scatter
                B = sq.shape[0]
                oh_w = torch.zeros((B, 128), device=dev, dtype=torch.float32)
                w_sq = sq[:, :24]
                w_ok = w_sq < 128
                oh_w.scatter_add_(1, w_sq.clamp(0, 127), w_ok.float())
                cnt_w = oh_w @ w_hl_mat  # [B, 38]

                oh_b = torch.zeros((B, 128), device=dev, dtype=torch.float32)
                b_sq = sq[:, 24:]
                b_ok = b_sq < 128
                oh_b.scatter_add_(1, b_sq.clamp(0, 127), b_ok.float())
                cnt_b = oh_b @ b_hl_mat  # [B, 38]

                gw = torch.cat([(cnt_w >= 2).float(), (cnt_w >= 3).float()], dim=1)
                gb = torch.cat([(cnt_b >= 2).float(), (cnt_b >= 3).float()], dim=1)
                is_b = (stm == 1).unsqueeze(1)
                parts.append(torch.cat([torch.where(is_b, gb, gw), torch.where(is_b, gw, gb)], dim=1))
            if mode in ("prog_summary", "both"):
                pf = pf_t[bi]  # [B, 2, 6]
                is_b = (stm == 1).unsqueeze(1)
                s0 = torch.where(is_b, pf[:, 1, :], pf[:, 0, :])
                s1 = torch.where(is_b, pf[:, 0, :], pf[:, 1, :])
                parts.append(torch.cat([s0, s1], dim=1))
            return torch.cat(parts, dim=1)

        best = (9.0, 0.0, 0)
        for ep in range(1, 6):
            base.train()
            perm = torch.randperm(N, device=dev)
            for s in range(0, N, bs):
                bi = perm[s:s + bs]
                stm = tr["stm"][bi].to(torch.int64)
                fw = ext.extract_batch(tr["sq"][bi], tr["w_pm"][bi], tr["b_pm"][bi], tr["cb"][bi], tr["cv"][bi], tr["qc"][bi], stm, 0)
                fb = ext.extract_batch(tr["sq"][bi], tr["w_pm"][bi], tr["b_pm"][bi], tr["cb"][bi], tr["cv"][bi], tr["qc"][bi], stm, 1)
                bkt = ext.select_buckets(tr["sq"][bi], tr["cb"][bi], tr["cv"][bi], stm)
                pred = base(fw, fb, stm, bkt)
                if aux_fc is not None:
                    pred = pred + aux_fc(get_extra(tr, tr_pf, bi)).squeeze(1)
                tgt = lam * tr["wdl"][bi] + (1.0 - lam) * torch.sigmoid(tr["score_cp"][bi] / K)
                loss = F.binary_cross_entropy_with_logits(pred * inv_k, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
                base.clamp_for_quantization()

            base.eval()
            with torch.no_grad():
                Nv = va["stm"].shape[0]
                preds = []
                bces = 0.0
                for s in range(0, Nv, 8192):
                    bi = torch.arange(s, min(Nv, s + 8192), device=dev)
                    stm = va["stm"][bi].to(torch.int64)
                    fw = ext.extract_batch(va["sq"][bi], va["w_pm"][bi], va["b_pm"][bi], va["cb"][bi], va["cv"][bi], va["qc"][bi], stm, 0)
                    fb = ext.extract_batch(va["sq"][bi], va["w_pm"][bi], va["b_pm"][bi], va["cb"][bi], va["cv"][bi], va["qc"][bi], stm, 1)
                    bkt = ext.select_buckets(va["sq"][bi], va["cb"][bi], va["cv"][bi], stm)
                    p = base(fw, fb, stm, bkt)
                    if aux_fc is not None:
                        p = p + aux_fc(get_extra(va, va_pf, bi)).squeeze(1)
                    bces += float(F.binary_cross_entropy_with_logits(p * inv_k, va["wdl"][bi], reduction="sum").item())
                    preds.append(p.cpu().numpy())
                bce_w = bces / Nv
                auc = roc_auc_fast(va["wdl"].cpu().numpy(), np.concatenate(preds))
                if bce_w < best[0]:
                    best = (bce_w, auc, ep)
        print(f"{name:24s} | ep={best[2]} val_wdl_bce={best[0]:.5f} val_auc={best[1]:.4f}")

    run_variant("base_das_p2c2_pw256", "none")
    run_variant("plus_hl_geom", "hl_geom")
    run_variant("plus_prog_summary", "prog_summary")
    run_variant("plus_both", "both")


if __name__ == "__main__":
    main()
