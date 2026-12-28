"""Focused pilot probing shared features (das+p2+c2), PairwiseMul, lambda, K, and AdamW+EMA vs AdEMAMix."""

from __future__ import annotations

import time
from features import (
    ACT_CRELU,
    ACT_PAIRWISE,
    ACT_SCRELU,
    BUCKET_NONE,
    BUCKET_URGENCY4,
    BUCKET_URGENCY8,
    FeatureSchema,
    PERSP_DUAL_ASYM_SHARED,
    PERSP_SINGLE,
)
from train import train_model


def main() -> None:
    import torch
    torch.set_num_threads(1)

    data = "nnue/data/texel_v1.rbin"
    split = "nnue/data/texel_v1.split.json"

    cases = [
        ("das_p2_c2_H128_crelu", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE), 128, ACT_CRELU, 4e-4, 0.5, "adamw", "wsd"),
        ("das_p2_c2_b4_H128_screlu", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_URGENCY4), 128, ACT_SCRELU, 4e-4, 0.5, "adamw", "wsd"),
        ("das_p2_c2_b8_H128_screlu", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_URGENCY8), 128, ACT_SCRELU, 4e-4, 0.5, "adamw", "wsd"),
        ("das_p2_c2_H128_lam1.0", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE), 128, ACT_SCRELU, 4e-4, 1.0, "adamw", "wsd"),
        ("das_p2_c2_H128_lam0.0", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE), 128, ACT_SCRELU, 4e-4, 0.0, "adamw", "wsd"),
        ("das_p2_c2_H128_ademamix", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE), 128, ACT_SCRELU, 2e-4, 0.5, "ademamix", "wsd"),
        ("das_p2_c2_H256_pw_wd1e-2_ft", FeatureSchema(PERSP_DUAL_ASYM_SHARED, 2, 2, 0, BUCKET_NONE), 256, ACT_PAIRWISE, 2.5e-4, 0.5, "adamw", "cosine"),
    ]

    t0 = time.perf_counter()
    print(f"{'Name':30s} | ep | loss    | wdl_bce | srch_bce | auc    | ema | time")
    for name, sc, H, act, lr, lam, opt, sched in cases:
        res = train_model(
            data_path=data, schema=sc, hidden_size=H, activation=act,
            epochs=6, batch_size=4096, lr=lr, weight_decay=0.0, head_wd=1e-2,
            lr_schedule=sched, use_ema=True, optimizer_name=opt,
            wdl_lambda=lam, eval_scale_k=1200.0, split_json=split, quiet=True,
        )
        b = res["best"]
        print(
            f"{name:30s} | {b['epoch']:2d} | {b['val_loss']:.5f} | {b['val_bce_wdl']:.5f} | "
            f"{b['val_bce_search']:.5f}  | {b['val_wdl_auc']:.4f} | {int(b.get('used_ema', False))}   | {res['config']['elapsed_s']:.1f}s"
        )
    print(f"Done in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
