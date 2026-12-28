"""Controlled Gen-1 Rithmomachia NNUE ablation suite on RTX 3050 CUDA.

Compares one axis at a time on an identical strict game-ID train/val split:
1. Orientation/perspective (single vs single+STM-split vs dual_asym vs dual_asym_shared)
2. Pyramid features (none vs layer-bits vs layer-bits+sq)
3. Common Victory counters & enemy-half/quiet-clock (none vs therm vs therm+eh vs +quiet)
4. Output buckets (1 vs 4 vs 8)
5. Activation (CReLU vs SCReLU)
6. Hidden size (128 vs 256 vs 384)
7. WDL blend lambda (0.0, 0.25, 0.5, 0.75, 1.0) evaluated on shared WDL & search-score BCE!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict

from features import (
    ACT_CRELU,
    ACT_PAIRWISE,
    ACT_SCRELU,
    BUCKET_NONE,
    BUCKET_URGENCY4,
    BUCKET_URGENCY8,
    FeatureSchema,
    PERSP_DUAL_ASYM,
    PERSP_DUAL_ASYM_SHARED,
    PERSP_SINGLE,
)
from train import train_model


def est_avx2_ops(schema: FeatureSchema, hidden: int) -> int:
    """Rough int16 SIMD vector ops per leaf eval (incremental update avg ~4 feats + output dot)."""
    avg_delta_feats = 2.5 if schema.persp_mode != PERSP_DUAL_ASYM_SHARED else 5.0
    if schema.pyr_mode >= 2:
        avg_delta_feats += 0.6
    if schema.cnt_mode >= 1:
        avg_delta_feats += 0.5
    if schema.quiet_mode >= 1:
        avg_delta_feats += 0.1
    if schema.hl_mode >= 1:
        avg_delta_feats += 0.8
    vecs = hidden // 16
    return int(round(schema.num_persp * (avg_delta_feats * vecs + vecs)))


def build_suite(default_k: float) -> List[Dict]:
    # Anchor config for one-factor-at-a-time ablations (centered on winning pilot design!)
    base = dict(
        persp_mode=PERSP_DUAL_ASYM_SHARED,
        pyr_mode=2,
        cnt_mode=2,
        quiet_mode=0,
        hl_mode=1,
        bucket_mode=BUCKET_NONE,
        stm_out_split=False,
        hidden=256,
        act=ACT_PAIRWISE,
        wdl_lambda=0.5,
        eval_scale_k=default_k,
        drop_captures=False,
    )
    cases = [
        ("anchor_das_p2_c2_hl1_H256_pw", {}),
        # 1. Perspective / orientation
        ("persp_single_nostm", dict(persp_mode=PERSP_SINGLE, stm_out_split=False)),
        ("persp_single_stmsplit", dict(persp_mode=PERSP_SINGLE, stm_out_split=True)),
        ("persp_dual_asym_noshare", dict(persp_mode=PERSP_DUAL_ASYM)),
        # 2. Pyramid features
        ("pyr_none", dict(pyr_mode=0)),
        ("pyr_bits_only", dict(pyr_mode=1)),
        # 3. Counters / enemy-half / quiet clock / HalfLine
        ("cnt_none", dict(cnt_mode=0)),
        ("cnt_therm_no_eh", dict(cnt_mode=1)),
        ("quiet_therm8", dict(quiet_mode=1)),
        ("hl_none", dict(hl_mode=0)),
        # 4. Output buckets
        ("bucket_urgency4", dict(bucket_mode=BUCKET_URGENCY4)),
        ("bucket_urgency8", dict(bucket_mode=BUCKET_URGENCY8)),
        # 5. Activation
        ("act_crelu", dict(act=ACT_CRELU)),
        ("act_screlu_H256", dict(act=ACT_SCRELU, hidden=256)),
        ("act_screlu_H128", dict(act=ACT_SCRELU, hidden=128)),
        # 6. Hidden size (PairwiseMul)
        ("hidden_128_pw", dict(hidden=128)),
        ("hidden_384_pw", dict(hidden=384)),
        # 7. WDL blend lambda (compare on shared val_bce_wdl & val_wdl_auc!)
        ("lam_0.00_search_only", dict(wdl_lambda=0.0)),
        ("lam_0.25", dict(wdl_lambda=0.25)),
        ("lam_0.75", dict(wdl_lambda=0.75)),
        ("lam_1.00_wdl_only", dict(wdl_lambda=1.0)),
        # 8. Target scale K (search cp -> sigmoid calibration)
        ("scale_k_400", dict(eval_scale_k=400.0)),
        ("scale_k_800", dict(eval_scale_k=800.0)),
        ("scale_k_1200", dict(eval_scale_k=1200.0)),
        # 9. Data filtering (all vs quiet-only, evaluated on same val set)
        ("data_quiet_only", dict(drop_captures=True)),
    ]
    out = []
    for name, overrides in cases:
        c = dict(base)
        c.update(overrides)
        c["name"] = name
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split-json", default=None)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-scale-k", type=float, default=400.0)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--out-json", default="nnue/ablation_results.json")
    ap.add_argument("--out-md", default="nnue/ABLATION_LOG.md")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    suite = build_suite(args.eval_scale_k)
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    results = []
    done_names = set()
    if args.resume and out_j.exists():
        prev = json.loads(out_j.read_text(encoding="utf-8"))
        results = prev.get("results", [])
        done_names = {r["name"] for r in results}
        print(f"Resuming {out_j}: skipping {len(done_names)} completed runs")
    t_all = time.perf_counter()

    def write_outputs() -> None:
        total_s = time.perf_counter() - t_all
        out_j.write_text(
            json.dumps(
                {
                    "dataset": args.data,
                    "epochs": args.epochs,
                    "eval_scale_k": args.eval_scale_k,
                    "total_elapsed_s": total_s,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        lines = [
            "# Gen-1 Rithmomachia NNUE Controlled Ablation Log",
            "",
            f"- **Dataset:** `{args.data}` (strict game-ID train/val split, 0 overlap)",
            f"- **Epochs/run:** `{args.epochs}`, **Batch size:** `{args.batch_size}`, **Eval scale K:** `{args.eval_scale_k}`",
            f"- **Total runtime:** `{total_s:.1f}s`",
            "",
            "| Experiment | Schema | F | B | H | Act | λ | K | Cap | Val Loss | WDL BCE | Search BCE | MAE (cp) | WDL AUC | AVX2 Ops | Params | Time (s) |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in results:
            lines.append(
                f"| `{r['name']}` | `{r['schema']}` | {r['num_features']:,} | {r['num_buckets']} | {r['hidden']} "
                f"| {r['act']} | {r['wdl_lambda']:.2f} | {r['eval_scale_k']:.0f} | {'drop' if r['drop_captures'] else 'keep'} | {r['val_loss']:.5f} | {r['val_bce_wdl']:.5f} "
                f"| {r['val_bce_search']:.5f} | {r['val_mae_cp']:.1f} | {r['val_wdl_auc']:.4f} "
                f"| {r['est_avx2_vec_ops']} | {r['params']:,} | {r['elapsed_s']:.1f} |"
            )
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    for i, c in enumerate(suite, 1):
        if c["name"] in done_names:
            continue
        schema = FeatureSchema(
            persp_mode=c["persp_mode"],
            pyr_mode=c["pyr_mode"],
            cnt_mode=c["cnt_mode"],
            quiet_mode=c["quiet_mode"],
            bucket_mode=c["bucket_mode"],
            stm_out_split=c["stm_out_split"],
            hl_mode=c["hl_mode"],
        )
        print(f"\n[{i}/{len(suite)}] === {c['name']} ({schema.short_name()} H={c['hidden']} K={c['eval_scale_k']}) ===")
        res = train_model(
            data_path=args.data,
            schema=schema,
            hidden_size=c["hidden"],
            activation=c["act"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=0.0,
            head_wd=1e-2,
            lr_schedule="wsd",
            use_ema=True,
            wdl_lambda=c["wdl_lambda"],
            eval_scale_k=c["eval_scale_k"],
            split_json=args.split_json,
            max_records=args.max_records,
            drop_captures=c["drop_captures"],
            quiet=False,
        )
        best = res["best"]
        ops = est_avx2_ops(schema, c["hidden"])
        results.append(
            {
                "name": c["name"],
                "schema": schema.short_name(),
                "num_features": schema.num_features,
                "num_buckets": schema.num_buckets,
                "hidden": c["hidden"],
                "act": {ACT_CRELU: "CReLU", ACT_SCRELU: "SCReLU", ACT_PAIRWISE: "PairwiseMul"}[c["act"]],
                "wdl_lambda": c["wdl_lambda"],
                "eval_scale_k": c["eval_scale_k"],
                "drop_captures": c["drop_captures"],
                "params": res["config"]["params"],
                "est_avx2_vec_ops": ops,
                "elapsed_s": res["config"]["elapsed_s"],
                "best_epoch": best["epoch"],
                "val_loss": best["val_loss"],
                "val_bce_wdl": best["val_bce_wdl"],
                "val_bce_search": best["val_bce_search"],
                "val_mae_cp": best["val_mae_cp"],
                "val_rmse_cp": best["val_rmse_cp"],
                "val_wdl_auc": best["val_wdl_auc"],
            }
        )
        write_outputs()

    write_outputs()
    total_s = time.perf_counter() - t_all
    print(f"\nAblations complete in {total_s:.1f}s -> {out_j} & {args.out_md}")


if __name__ == "__main__":
    main()
