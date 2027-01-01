"""Export a trained RithNNUE checkpoint to versioned .rnnue binary + JSON metadata + .rpar parity sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from features import FeatureSchema, GPUFeatureExtractor
from model import RithNNUE
from rbin_loader import filter_positions, game_id_train_val_split, load_rbin

HEADER_FMT = "<4sIIIHBBBBBBBBBBiiiIBBBB4I"
HEADER_SIZE = 64
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def export_rnnue(
    ckpt_path: str | Path,
    out_path: str | Path,
    data_path: str | Path | None = None,
    parity_out: str | Path | None = None,
    parity_count: int = 1500,
    split_json: str | Path | None = None,
    val_seed: int = 42,
    qb_override: int | None = None,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if qb_override is not None:
        cfg = dict(cfg)
        cfg["qb"] = int(qb_override)
    schema = FeatureSchema(**cfg["schema"])
    model = RithNNUE(
        schema=schema,
        hidden_size=cfg["hidden_size"],
        activation=cfg["activation"],
        qa=cfg["qa"],
        qb=cfg["qb"],
        scale_cp=cfg["scale_cp"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.clamp_for_quantization()

    q = model.quantize_tensors()
    payload = (
        q["ft_w_q"].tobytes(order="C")
        + q["ft_b_q"].tobytes(order="C")
        + q["out_w_q"].tobytes(order="C")
        + q["out_b_q"].tobytes(order="C")
    )
    payload_sha = hashlib.sha256(payload).digest()
    sha_head = struct.unpack("<I", payload_sha[:4])[0]

    flags = 0
    if schema.persp_mode == 0 and schema.stm_out_split:
        flags |= 1
    flags |= 2  # has_ft_bias

    header = struct.pack(
        HEADER_FMT,
        b"RNNU",
        1,  # version
        1,  # feature_schema_ver
        schema.num_features,
        cfg["hidden_size"],
        schema.num_persp,
        schema.persp_mode,
        cfg["activation"],
        schema.bucket_mode,
        schema.num_buckets,
        schema.pyr_mode,
        schema.cnt_mode,
        schema.quiet_mode,
        flags,
        schema.hl_mode,  # promoted from reserved0 (0=none, 1=half-line occupancy)
        cfg["qa"],
        cfg["qb"],
        cfg["scale_cp"],
        sha_head,
        schema.triad_mode, schema.siege_mode, 0, 0,
        0, 0, 0, 0,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(header)
        f.write(payload)

    file_sha = sha256_file(out_p)
    meta = {
        "file": str(out_p),
        "file_size_bytes": out_p.stat().st_size,
        "sha256": file_sha,
        "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": 1,
        "feature_schema_ver": 1,
        "config": cfg,
        "schema_short": schema.short_name(),
        "num_features": schema.num_features,
        "num_buckets": schema.num_buckets,
        "num_persp": schema.num_persp,
        "quant_stats": {
            "ft_w_min": int(q["ft_w_q"].min()),
            "ft_w_max": int(q["ft_w_q"].max()),
            "ft_b_min": int(q["ft_b_q"].min()),
            "ft_b_max": int(q["ft_b_q"].max()),
            "out_w_min": int(q["out_w_q"].min()),
            "out_w_max": int(q["out_w_q"].max()),
            "out_b_min": int(q["out_b_q"].min()),
            "out_b_max": int(q["out_b_q"].max()),
        },
        "train_metrics": ckpt.get("metrics", {}),
        "dataset_path": str(data_path) if data_path else ckpt.get("dataset_path"),
        "dataset_sha256": sha256_file(Path(data_path)) if (data_path and Path(data_path).exists()) else ckpt.get("dataset_sha256"),
    }

    # Build held-out parity bundle (.rpar) containing diverse tactical/edge positions
    if parity_out and data_path:
        _, recs = load_rbin(data_path)
        _, val_idx, split_stats = game_id_train_val_split(recs, val_frac=0.10, seed=val_seed, split_json=split_json)
        val_recs = recs[val_idx]
        # Stratify diverse buckets: pyramid damaged, near de Bonis, near de Corpore, high quiet clock, general
        rng = np.random.default_rng(12345)
        picked = []

        def take(mask: np.ndarray, k: int) -> None:
            cand = np.nonzero(mask)[0]
            if len(cand) == 0:
                return
            rng.shuffle(cand)
            picked.extend(cand[:k].tolist())

        pyr_dmg = (val_recs["w_pyr_mask"] != 0x3F) | (val_recs["b_pyr_mask"] != 0x1F)
        near_bonis = (val_recs["cap_value"][:, 0] >= 200) | (val_recs["cap_value"][:, 1] >= 200)
        near_corp = (val_recs["cap_bodies"][:, 0] >= 4) | (val_recs["cap_bodies"][:, 1] >= 4)
        high_qc = val_recs["quiet_clock"] >= 20
        early = val_recs["ply"] <= 14

        take(pyr_dmg, 250)
        take(near_bonis, 250)
        take(near_corp, 250)
        take(high_qc, 150)
        take(early, 150)
        clean = filter_positions(val_recs, drop_rand_opening=True, drop_mate_scores=True)
        take(clean, parity_count)

        # Deduplicate preserving order and trim to parity_count
        seen = set()
        sel_idx = []
        for idx in picked:
            if idx not in seen:
                seen.add(idx)
                sel_idx.append(idx)
            if len(sel_idx) >= parity_count:
                break
        sample = val_recs[np.array(sel_idx, dtype=np.int64)]

        ext = GPUFeatureExtractor(schema, torch.device("cpu"))
        float_cp, quant_cp, max_abs_acc, ovf = model.eval_quantized_reference(ext, sample)
        assert ovf == 0, f"Accumulator int16 overflow detected ({ovf})!"

        par_p = Path(parity_out)
        par_p.parent.mkdir(parents=True, exist_ok=True)
        with par_p.open("wb") as pf:
            pf.write(struct.pack("<4sIII", b"RPAR", 1, len(sample), 0))
            for i in range(len(sample)):
                r = sample[i]
                pf.write(
                    struct.pack(
                        "<BBBBBBHH48sfi14s",
                        int(r["stm"]),
                        int(r["w_pyr_mask"]),
                        int(r["b_pyr_mask"]),
                        int(r["quiet_clock"]),
                        int(r["cap_bodies"][0]),
                        int(r["cap_bodies"][1]),
                        int(r["cap_value"][0]),
                        int(r["cap_value"][1]),
                        r["sq"].tobytes(),
                        float(float_cp[i]),
                        int(quant_cp[i]),
                        b"\x00" * 14,
                    )
                )

        diff = np.abs(quant_cp.astype(np.float64) - float_cp.astype(np.float64))
        corr = float(np.corrcoef(float_cp, quant_cp)[0, 1]) if np.std(float_cp) > 1e-6 else 0.0
        meta["parity"] = {
            "sample_file": str(par_p),
            "sample_count": int(len(sample)),
            "split_stats": split_stats,
            "mean_abs_err_cp": float(diff.mean()),
            "max_abs_err_cp": float(diff.max()),
            "pearson_r": corr,
            "max_abs_acc_int16": int(max_abs_acc),
            "overflow_count": int(ovf),
            "strata": {
                "pyr_damaged": int(((sample["w_pyr_mask"] != 0x3F) | (sample["b_pyr_mask"] != 0x1F)).sum()),
                "near_de_bonis": int(((sample["cap_value"][:, 0] >= 200) | (sample["cap_value"][:, 1] >= 200)).sum()),
                "near_de_corpore": int(((sample["cap_bodies"][:, 0] >= 4) | (sample["cap_bodies"][:, 1] >= 4)).sum()),
                "high_quiet_clock": int((sample["quiet_clock"] >= 20).sum()),
            },
        }

    meta_path = out_p.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {out_p} ({out_p.stat().st_size:,} B, sha256={file_sha[:12]}...)")
    if "parity" in meta:
        pm = meta["parity"]
        print(
            f"Parity bundle {pm['sample_file']} ({pm['sample_count']} pos): "
            f"MAE={pm['mean_abs_err_cp']:.3f} cp, max={pm['max_abs_err_cp']:.3f} cp, "
            f"r={pm['pearson_r']:.6f}, peak_acc={pm['max_abs_acc_int16']}/32767, ovf={pm['overflow_count']}"
        )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--parity-out", default=None)
    ap.add_argument("--parity-count", type=int, default=1500)
    ap.add_argument("--split-json", default=None)
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--qb", type=int, default=None, help="Optional output weight quantization scale override (e.g. 128 or 256)")
    args = ap.parse_args()
    export_rnnue(
        args.ckpt, args.out, args.data, args.parity_out,
        args.parity_count, args.split_json, args.val_seed, args.qb
    )


if __name__ == "__main__":
    main()
