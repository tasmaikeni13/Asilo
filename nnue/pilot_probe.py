"""Fast GPU regularization & architecture pilot on Stage A (texel_v1.rbin)."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from features import (
    ACT_CRELU,
    ACT_PAIRWISE,
    ACT_SCRELU,
    BUCKET_NONE,
    BUCKET_URGENCY4,
    FeatureSchema,
    GPUFeatureExtractor,
    PERSP_DUAL_ASYM,
    PERSP_DUAL_ASYM_SHARED,
    PERSP_SINGLE,
)
from model import RithNNUE
from rbin_loader import filter_positions, game_id_train_val_split, load_rbin, stm_targets
from train import evaluate_split, pack_tensors_to_device


def main() -> None:
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hdr, recs = load_rbin("nnue/data/texel_v1.rbin")
    tr_idx, va_idx, stats = game_id_train_val_split(recs, split_json="nnue/data/texel_v1.split.json")
    km = filter_positions(recs, drop_rand_opening=True, drop_mate_scores=True)
    tr_idx, va_idx = tr_idx[km[tr_idx]], va_idx[km[va_idx]]
    sc, wdl = stm_targets(hdr, recs)
    tr = pack_tensors_to_device(recs[tr_idx], sc[tr_idx], wdl[tr_idx], dev)
    va = pack_tensors_to_device(recs[va_idx], sc[va_idx], wdl[va_idx], dev)
    N = len(tr_idx)
    print(f"Pilot loaded: train={N:,} ({stats['train_games']}g), val={len(va_idx):,} ({stats['val_games']}g), dev={dev}")

    def run(name, schema, H, act, lr, wd, lam=0.5, K=1200.0, bs=4096, epochs=8, ft_drop=0.0):
        torch.manual_seed(42)
        ext = GPUFeatureExtractor(schema, dev)
        m = RithNNUE(schema, H, act, scale_cp=400).to(dev)
        opt = torch.optim.AdamW(
            [
                {"params": [m.ft_weight, m.ft_bias], "weight_decay": wd},
                {"params": [m.out_weight, m.out_bias], "weight_decay": min(wd, 1e-2)},
            ],
            lr=lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((N + bs - 1) // bs))
        inv_k = 400.0 / K
        best = {"val_loss": 9.0, "val_wdl_auc": 0.0, "val_bce_wdl": 9.0, "val_bce_search": 9.0, "epoch": 0}
        t0 = time.perf_counter()
        pad = ext.pad_idx
        for ep in range(1, epochs + 1):
            m.train()
            perm = torch.randperm(N, device=dev)
            for s in range(0, N, bs):
                bi = perm[s : s + bs]
                stm = tr["stm"][bi].to(torch.int64)
                fw = ext.extract_batch(tr["sq"][bi], tr["w_pm"][bi], tr["b_pm"][bi], tr["cb"][bi], tr["cv"][bi], tr["qc"][bi], stm, 0)
                fb = ext.extract_batch(tr["sq"][bi], tr["w_pm"][bi], tr["b_pm"][bi], tr["cb"][bi], tr["cv"][bi], tr["qc"][bi], stm, 1) if m.num_persp == 2 else None
                if ft_drop > 0.0:
                    fw = torch.where(torch.rand_like(fw.float()) < ft_drop, pad, fw)
                    if fb is not None:
                        fb = torch.where(torch.rand_like(fb.float()) < ft_drop, pad, fb)
                bkt = ext.select_buckets(tr["sq"][bi], tr["cb"][bi], tr["cv"][bi], stm)
                pred = m(fw, fb, stm, bkt)
                tgt = lam * tr["wdl"][bi] + (1.0 - lam) * torch.sigmoid(tr["score_cp"][bi] / K)
                loss = F.binary_cross_entropy_with_logits(pred * inv_k, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                sched.step()
                m.clamp_for_quantization()
            vm = evaluate_split(m, ext, va, 8192, K, lam)
            if vm["val_bce_wdl"] < best["val_bce_wdl"]:
                best = dict(vm, epoch=ep)
        print(
            f"{name:34s} | ep={best['epoch']:2d} loss={best['val_loss']:.5f} "
            f"wdl={best['val_bce_wdl']:.5f} srch={best['val_bce_search']:.5f} "
            f"auc={best['val_wdl_auc']:.4f} ({time.perf_counter()-t0:.1f}s)"
        )

    s_da = FeatureSchema(PERSP_DUAL_ASYM, 1, 1, 0, BUCKET_NONE, False)
    s_das = FeatureSchema(PERSP_DUAL_ASYM_SHARED, 1, 1, 0, BUCKET_NONE, False)
    s_das_b4 = FeatureSchema(PERSP_DUAL_ASYM_SHARED, 1, 1, 0, BUCKET_URGENCY4, False)
    s_s = FeatureSchema(PERSP_SINGLE, 1, 1, 0, BUCKET_NONE, True)
    s_s_p2 = FeatureSchema(PERSP_SINGLE, 2, 2, 0, BUCKET_NONE, True)

    run("da_H256_wd1e-2_lr4e-4", s_da, 256, ACT_SCRELU, 4e-4, 1e-2)
    run("da_H256_wd1e-1_lr4e-4", s_da, 256, ACT_SCRELU, 4e-4, 1e-1)
    run("da_H256_wd1e-2_drop0.15", s_da, 256, ACT_SCRELU, 4e-4, 1e-2, ft_drop=0.15)
    run("da_H128_wd2e-2_lr4e-4", s_da, 128, ACT_SCRELU, 4e-4, 2e-2)
    run("da_H64_wd2e-2_lr6e-4", s_da, 64, ACT_SCRELU, 6e-4, 2e-2)
    run("da_H32_wd1e-2_lr8e-4", s_da, 32, ACT_SCRELU, 8e-4, 1e-2)
    run("single_stms_H128_wd5e-2", s_s, 128, ACT_SCRELU, 5e-4, 5e-2)
    run("single_stms_p2c2_H128_wd5e-2", s_s_p2, 128, ACT_SCRELU, 5e-4, 5e-2)
    run("das_H128_wd5e-2_lr4e-4", s_das, 128, ACT_SCRELU, 4e-4, 5e-2)
    run("das_b4_H128_wd5e-2_lr4e-4", s_das_b4, 128, ACT_SCRELU, 4e-4, 5e-2)
    run("das_H256_pairwise_wd5e-2", s_das, 256, ACT_PAIRWISE, 4e-4, 5e-2)
    run("das_H128_crelu_wd5e-2", s_das, 128, ACT_CRELU, 4e-4, 5e-2)
    run("das_H128_wd5e-2_lam1.0", s_das, 128, ACT_SCRELU, 4e-4, 5e-2, lam=1.0)
    run("das_H128_wd5e-2_lam0.0", s_das, 128, ACT_SCRELU, 4e-4, 5e-2, lam=0.0)


if __name__ == "__main__":
    main()
