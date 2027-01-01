"""Fast CUDA training script for Rithmomachia Gen-1 NNUE (strict game-ID split)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from features import ACT_CRELU, ACT_PAIRWISE, ACT_SCRELU, FeatureSchema, GPUFeatureExtractor
from model import RithNNUE
from rbin_loader import (
    filter_positions,
    game_id_train_val_split,
    load_rbin,
    stm_targets,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def pack_tensors_to_device(
    recs: np.ndarray,
    score_stm: np.ndarray,
    wdl_stm: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    # ~60 bytes per position -> 4M positions = 240 MB VRAM (fits trivially in 6 GB RTX 3050!)
    return {
        "sq": torch.from_numpy(np.ascontiguousarray(recs["sq"])).to(device, dtype=torch.uint8),
        "w_pm": torch.from_numpy(np.ascontiguousarray(recs["w_pyr_mask"])).to(device, dtype=torch.uint8),
        "b_pm": torch.from_numpy(np.ascontiguousarray(recs["b_pyr_mask"])).to(device, dtype=torch.uint8),
        "cb": torch.from_numpy(np.ascontiguousarray(recs["cap_bodies"])).to(device, dtype=torch.uint8),
        "cv": torch.from_numpy(np.ascontiguousarray(recs["cap_value"])).to(device, dtype=torch.int32),
        "qc": torch.from_numpy(np.ascontiguousarray(recs["quiet_clock"])).to(device, dtype=torch.uint8),
        "stm": torch.from_numpy(np.ascontiguousarray(recs["stm"])).to(device, dtype=torch.uint8),
        "score_cp": torch.from_numpy(np.ascontiguousarray(score_stm)).to(device, dtype=torch.float32),
        "wdl": torch.from_numpy(np.ascontiguousarray(wdl_stm)).to(device, dtype=torch.float32),
    }


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUC on binary targets (wins vs losses, ignoring draws)."""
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
    sum_pos = ranks[y == 1.0].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_split(
    model: RithNNUE,
    ext: GPUFeatureExtractor,
    data: Dict[str, torch.Tensor],
    batch_size: int,
    eval_scale_k: float,
    wdl_lambda: float,
) -> Dict[str, float]:
    model.eval()
    N = data["stm"].shape[0]
    sum_loss = 0.0
    sum_bce_wdl = 0.0
    sum_bce_s = 0.0
    sum_mae_cp = 0.0
    sum_rmse_cp = 0.0
    all_pred_p = []
    all_wdl = []
    scale_cp = float(model.scale_cp)
    inv_k = scale_cp / eval_scale_k

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        sq = data["sq"][start:end]
        w_pm = data["w_pm"][start:end]
        b_pm = data["b_pm"][start:end]
        cb = data["cb"][start:end]
        cv = data["cv"][start:end]
        qc = data["qc"][start:end]
        stm = data["stm"][start:end].to(torch.int64)
        sc = data["score_cp"][start:end]
        wdl = data["wdl"][start:end]

        fw = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 0)
        fb = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 1) if model.num_persp == 2 else None
        bkt = ext.select_buckets(sq, cb, cv, stm)

        pred = model(fw, fb, stm, bkt)
        pred_cp = pred * scale_cp
        pred_logit = pred * inv_k
        tgt_s = torch.sigmoid(sc / eval_scale_k)
        tgt = wdl_lambda * wdl + (1.0 - wdl_lambda) * tgt_s

        bce = F.binary_cross_entropy_with_logits(pred_logit, tgt, reduction="sum")
        bce_wdl = F.binary_cross_entropy_with_logits(pred_logit, wdl, reduction="sum")
        bce_s = F.binary_cross_entropy_with_logits(pred_logit, tgt_s, reduction="sum")
        diff = pred_cp - sc
        sum_loss += float(bce.item())
        sum_bce_wdl += float(bce_wdl.item())
        sum_bce_s += float(bce_s.item())
        sum_mae_cp += float(diff.abs().sum().item())
        sum_rmse_cp += float((diff * diff).sum().item())
        all_pred_p.append(torch.sigmoid(pred_logit).cpu().numpy())
        all_wdl.append(wdl.cpu().numpy())

    pred_p = np.concatenate(all_pred_p)
    wdl_np = np.concatenate(all_wdl)
    return {
        "val_loss": sum_loss / N,
        "val_bce_wdl": sum_bce_wdl / N,
        "val_bce_search": sum_bce_s / N,
        "val_mae_cp": sum_mae_cp / N,
        "val_rmse_cp": math.sqrt(sum_rmse_cp / N),
        "val_wdl_auc": roc_auc_fast(wdl_np, pred_p),
    }


def train_model(
    data_path: str,
    schema: FeatureSchema,
    hidden_size: int = 256,
    activation: int = ACT_SCRELU,
    epochs: int = 30,
    batch_size: int = 8192,
    lr: float = 1.5e-3,
    weight_decay: float = 0.0,
    head_wd: float = 1e-2,
    lr_schedule: str = "wsd",
    use_ema: bool = True,
    ema_decay: float = 0.995,
    optimizer_name: str = "adamw",
    sam_rho: float = 0.05,
    wdl_lambda: float = 0.5,
    eval_scale_k: float = 400.0,
    qa: int = 255,
    qb: int = 64,
    scale_cp: int = 400,
    seed: int = 42,
    val_frac: float = 0.10,
    split_json: str | None = None,
    replay_data_path: str | None = None,
    replay_split_json: str | None = None,
    replay_frac: float = 0.0,
    rare_cv_mult: int = 1,
    max_records: int | None = None,
    drop_captures: bool = False,
    drop_imm_proper: bool = False,
    max_abs_score: int = 12000,
    save_ckpt: str | None = None,
    curve_out: str | None = None,
    quiet: bool = False,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    hdr, recs = load_rbin(data_path, max_records=max_records)
    tr_idx, va_idx, split_stats = game_id_train_val_split(recs, val_frac=val_frac, seed=42, split_json=split_json)

    # Filter AFTER game-ID split so split identity is completely invariant.
    # Validation set keeps captures even when drop_captures=True so ablations share identical val!
    tr_keep_mask = filter_positions(
        recs,
        drop_rand_opening=True,
        drop_mate_scores=True,
        drop_imm_proper=drop_imm_proper,
        drop_captures=drop_captures,
        max_abs_score=max_abs_score,
    )
    va_keep_mask = filter_positions(
        recs,
        drop_rand_opening=True,
        drop_mate_scores=True,
        drop_imm_proper=drop_imm_proper,
        drop_captures=False,
        max_abs_score=max_abs_score,
    )
    tr_idx = tr_idx[tr_keep_mask[tr_idx]]
    va_idx = va_idx[va_keep_mask[va_idx]]

    score_stm, wdl_stm = stm_targets(hdr, recs)
    tr_recs = recs[tr_idx]
    tr_score = score_stm[tr_idx]
    tr_wdl = wdl_stm[tr_idx]
    va_recs = recs[va_idx]
    va_score = score_stm[va_idx]
    va_wdl = wdl_stm[va_idx]

    # Check zero game-ID overlap on primary dataset after filtering
    assert len(np.intersect1d(np.unique(tr_recs["game_id"]), np.unique(va_recs["game_id"]))) == 0
    del recs, score_stm, wdl_stm

    replay_stats = None
    if replay_data_path and replay_frac > 0.0:
        rhdr, rrecs = load_rbin(replay_data_path)
        rtr_idx, _, rsplit_stats = game_id_train_val_split(
            rrecs, val_frac=val_frac, seed=42, split_json=replay_split_json
        )
        rkeep = filter_positions(
            rrecs,
            drop_rand_opening=True,
            drop_mate_scores=True,
            drop_imm_proper=drop_imm_proper,
            drop_captures=drop_captures,
            max_abs_score=max_abs_score,
        )
        rtr_idx = rtr_idx[rkeep[rtr_idx]]
        target_replay = min(len(rtr_idx), int(round(len(tr_recs) * replay_frac)))
        rng = np.random.default_rng(seed + 10007)
        if target_replay < len(rtr_idx):
            chosen = rng.choice(rtr_idx, size=target_replay, replace=False)
        else:
            chosen = rtr_idx
        rscore_stm, rwdl_stm = stm_targets(rhdr, rrecs)
        tr_recs = np.concatenate([tr_recs, rrecs[chosen]])
        tr_score = np.concatenate([tr_score, rscore_stm[chosen]])
        tr_wdl = np.concatenate([tr_wdl, rwdl_stm[chosen]])
        replay_stats = {
            "path": str(replay_data_path),
            "frac_requested": float(replay_frac),
            "positions_added": int(len(chosen)),
            "split_stats": rsplit_stats,
        }
        del rrecs, rscore_stm, rwdl_stm

    # Optional train-only oversampling of rare Common-Victory / high-urgency endgame positions (zero val leakage!)
    rare_cv_added = 0
    if rare_cv_mult > 1:
        wk = tr_recs["win_kind"]
        max_b = np.maximum(tr_recs["cap_bodies"][:, 0], tr_recs["cap_bodies"][:, 1])
        max_v = np.maximum(tr_recs["cap_value"][:, 0], tr_recs["cap_value"][:, 1])
        rare_mask = (wk == 4) | (wk == 5) | (max_b >= 5) | (max_v >= 300)
        rare_idx = np.nonzero(rare_mask)[0]
        if len(rare_idx) > 0:
            reps = rare_cv_mult - 1
            tr_recs = np.concatenate([tr_recs] + [tr_recs[rare_idx]] * reps)
            tr_score = np.concatenate([tr_score] + [tr_score[rare_idx]] * reps)
            tr_wdl = np.concatenate([tr_wdl] + [tr_wdl[rare_idx]] * reps)
            rare_cv_added = int(len(rare_idx) * reps)

    tr_data = pack_tensors_to_device(tr_recs, tr_score, tr_wdl, device)
    va_data = pack_tensors_to_device(va_recs, va_score, va_wdl, device)
    N_tr_final = len(tr_recs)
    N_va_final = len(va_recs)
    del tr_recs, tr_score, tr_wdl, va_recs, va_score, va_wdl

    ext = GPUFeatureExtractor(schema, device)
    model = RithNNUE(schema, hidden_size=hidden_size, activation=activation, qa=qa, qb=qb, scale_cp=scale_cp).to(device)
    model.clamp_for_quantization()

    # Fused AdamW (FT weight_decay=0 by default, dense head WD=head_wd) or AdEMAMix / SAM / SAM-head
    param_groups = [
        {"params": [model.ft_weight, model.ft_bias], "weight_decay": weight_decay},
        {"params": [model.out_weight, model.out_bias], "weight_decay": head_wd},
    ]
    is_sam = optimizer_name in ("sam", "sam_head")
    sam_params = (
        [model.out_weight, model.out_bias]
        if optimizer_name == "sam_head"
        else list(model.parameters())
    )
    if optimizer_name == "ademamix":
        # Lightweight PyTorch AdEMAMix implementation (alpha=8, beta3=0.999) for FT WD=0 A/B
        opt_state = {
            "m1": [torch.zeros_like(p) for p in model.parameters()],
            "m2": [torch.zeros_like(p) for p in model.parameters()],
            "v": [torch.zeros_like(p) for p in model.parameters()],
        }
        optimizer = None
    else:
        fused_ok = (device.type == "cuda")
        try:
            optimizer = torch.optim.AdamW(param_groups, lr=lr, fused=fused_ok)
        except TypeError:
            optimizer = torch.optim.AdamW(param_groups, lr=lr)
        opt_state = None

    N_tr = N_tr_final
    steps_per_epoch = max(1, (N_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(10, total_steps // 20))
    decay_start = int(total_steps * 0.70) if lr_schedule == "wsd" else warmup_steps

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if lr_schedule == "wsd":
            if step < decay_start:
                return 1.0
            prog = float(step - decay_start) / float(max(1, total_steps - decay_start))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda) if optimizer is not None else None
    ema_state = [p.detach().clone() for p in model.parameters()] if use_ema else None
    ema_active_step = int(total_steps * 0.50)

    def apply_ademamix_step(cur_lr: float, step_num: int) -> None:
        b1, b2, b3, eps = 0.9, 0.999, 0.999, 1e-8
        alpha = min(8.0, 8.0 * step_num / max(1.0, float(total_steps) * 0.25))
        bc1 = 1.0 - b1 ** step_num
        bc2 = 1.0 - b2 ** step_num
        params = list(model.parameters())
        wds = [weight_decay, weight_decay, head_wd, head_wd]
        with torch.no_grad():
            for idx_p, (p, wd_p) in enumerate(zip(params, wds)):
                if p.grad is None:
                    continue
                g = p.grad
                if wd_p > 0.0:
                    p.mul_(1.0 - cur_lr * wd_p)
                m1 = opt_state["m1"][idx_p]
                m2 = opt_state["m2"][idx_p]
                v = opt_state["v"][idx_p]
                m1.mul_(b1).add_(g, alpha=1.0 - b1)
                m2.mul_(b3).add_(g, alpha=1.0 - b3)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                upd = (m1 / bc1) + alpha * m2
                p.addcdiv_(upd, denom, value=-cur_lr)

    inv_k = float(scale_cp) / float(eval_scale_k)
    best_val = 1e9
    best_metrics: Dict = {}
    best_state = None
    curve = []
    step_idx = 0

    act_name = {ACT_CRELU: "CReLU", ACT_SCRELU: "SCReLU", ACT_PAIRWISE: "PairwiseMul"}[activation]
    if not quiet:
        print(
            f"Training {schema.short_name()} H={hidden_size} act={act_name} "
            f"F={schema.num_features} B={schema.num_buckets} lam={wdl_lambda} K={eval_scale_k} "
            f"opt={optimizer_name} sched={lr_schedule} ft_wd={weight_decay} head_wd={head_wd} ema={use_ema} "
            f"train={N_tr:,} val={N_va_final:,} device={device}"
            + (f" replay={replay_stats['positions_added']:,}" if replay_stats else "")
        )

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(N_tr, device=device)
        tr_loss_sum = 0.0

        for start in range(0, N_tr, batch_size):
            end = min(N_tr, start + batch_size)
            bi = perm[start:end]
            sq = tr_data["sq"][bi]
            w_pm = tr_data["w_pm"][bi]
            b_pm = tr_data["b_pm"][bi]
            cb = tr_data["cb"][bi]
            cv = tr_data["cv"][bi]
            qc = tr_data["qc"][bi]
            stm = tr_data["stm"][bi].to(torch.int64)
            sc = tr_data["score_cp"][bi]
            wdl = tr_data["wdl"][bi]

            fw = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 0)
            fb = ext.extract_batch(sq, w_pm, b_pm, cb, cv, qc, stm, 1) if model.num_persp == 2 else None
            bkt = ext.select_buckets(sq, cb, cv, stm)

            pred = model(fw, fb, stm, bkt)
            tgt_s = torch.sigmoid(sc / eval_scale_k)
            tgt = wdl_lambda * wdl + (1.0 - wdl_lambda) * tgt_s
            loss = F.binary_cross_entropy_with_logits(pred * inv_k, tgt)

            loss.backward()
            cur_lr = lr * lr_lambda(step_idx)
            if is_sam:
                with torch.no_grad():
                    grad_sq = sum(
                        (p.grad.detach().float() ** 2).sum()
                        for p in sam_params
                        if p.grad is not None
                    )
                    gnorm = torch.sqrt(grad_sq + 1e-12)
                    scale = sam_rho / (gnorm + 1e-12)
                    eps_list = []
                    for p in sam_params:
                        if p.grad is not None:
                            e_w = p.grad * scale
                            p.add_(e_w)
                            eps_list.append(e_w)
                        else:
                            eps_list.append(None)
                model.zero_grad(set_to_none=True)
                pred2 = model(fw, fb, stm, bkt)
                loss2 = F.binary_cross_entropy_with_logits(pred2 * inv_k, tgt)
                loss2.backward()
                with torch.no_grad():
                    for p, e_w in zip(sam_params, eps_list):
                        if e_w is not None:
                            p.sub_(e_w)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            elif optimizer is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                apply_ademamix_step(cur_lr, step_idx + 1)
                model.zero_grad(set_to_none=True)
            model.clamp_for_quantization()
            if ema_state is not None:
                with torch.no_grad():
                    if step_idx < ema_active_step:
                        for ep_t, p in zip(ema_state, model.parameters()):
                            ep_t.copy_(p)
                    else:
                        for ep_t, p in zip(ema_state, model.parameters()):
                            ep_t.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            tr_loss_sum += float(loss.item()) * (end - start)
            step_idx += 1

        # Evaluate raw model; if EMA active during cooldown, also evaluate EMA and pick better!
        val_m = evaluate_split(model, ext, va_data, max(batch_size, 8192), eval_scale_k, wdl_lambda)
        used_ema = False
        chosen_state = None
        if val_m["val_loss"] < best_val and save_ckpt:
            chosen_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ema_state is not None and step_idx >= ema_active_step:
            backup = [p.detach().clone() for p in model.parameters()]
            with torch.no_grad():
                for p, ep_t in zip(model.parameters(), ema_state):
                    p.copy_(ep_t)
                model.clamp_for_quantization()
            val_ema = evaluate_split(model, ext, va_data, max(batch_size, 8192), eval_scale_k, wdl_lambda)
            if val_ema["val_loss"] < val_m["val_loss"]:
                val_m = val_ema
                used_ema = True
                if val_ema["val_loss"] < best_val and save_ckpt:
                    chosen_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            with torch.no_grad():
                for p, bp in zip(model.parameters(), backup):
                    p.copy_(bp)
        if chosen_state is not None and val_m["val_loss"] < best_val:
            best_state = chosen_state

        ep_ms = (time.perf_counter() - ep_t0) * 1000.0
        row = {
            "epoch": ep,
            "train_loss": tr_loss_sum / N_tr,
            "lr": float(cur_lr),
            "used_ema": used_ema,
            "epoch_ms": ep_ms,
            **val_m,
        }
        curve.append(row)

        if val_m["val_loss"] < best_val:
            best_val = val_m["val_loss"]
            best_metrics = dict(row)

        if not quiet and (ep == 1 or ep == epochs or ep % max(1, epochs // 10) == 0):
            print(
                f"  ep {ep:2d}/{epochs} | tr={row['train_loss']:.5f} val={row['val_loss']:.5f} "
                f"wdl_bce={row['val_bce_wdl']:.5f} srch_bce={row['val_bce_search']:.5f} "
                f"mae={row['val_mae_cp']:.1f}cp auc={row['val_wdl_auc']:.4f} ({ep_ms:.0f}ms)"
            )

    elapsed_s = time.perf_counter() - t0
    cfg = {
        "schema": {
            "persp_mode": schema.persp_mode,
            "pyr_mode": schema.pyr_mode,
            "cnt_mode": schema.cnt_mode,
            "quiet_mode": schema.quiet_mode,
            "bucket_mode": schema.bucket_mode,
            "stm_out_split": schema.stm_out_split,
            "hl_mode": schema.hl_mode,
            "triad_mode": schema.triad_mode,
            "siege_mode": schema.siege_mode,
        },
        "hidden_size": hidden_size,
        "activation": activation,
        "qa": qa,
        "qb": qb,
        "scale_cp": scale_cp,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "head_wd": head_wd,
        "optimizer": optimizer_name,
        "sam_rho": sam_rho if is_sam else 0.0,
        "lr_schedule": lr_schedule,
        "use_ema": use_ema,
        "ema_decay": ema_decay,
        "wdl_lambda": wdl_lambda,
        "eval_scale_k": eval_scale_k,
        "seed": seed,
        "drop_captures": drop_captures,
        "drop_imm_proper": drop_imm_proper,
        "max_abs_score": max_abs_score,
        "split_stats": split_stats,
        "replay_stats": replay_stats,
        "rare_cv_mult": int(rare_cv_mult),
        "rare_cv_added": int(rare_cv_added),
        "filtered_train_positions": int(N_tr),
        "filtered_val_positions": int(N_va_final),
        "elapsed_s": elapsed_s,
        "params": int(model.num_features * hidden_size + hidden_size + model.num_buckets * (model.num_persp * model.out_dim_per_persp + 1)),
    }

    if save_ckpt and best_state is not None:
        cp = Path(save_ckpt)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": cfg,
                "model_state": best_state,
                "metrics": best_metrics,
                "curve": curve,
                "dataset_path": str(data_path),
                "dataset_sha256": sha256_file(Path(data_path)),
            },
            cp,
        )
        if not quiet:
            print(f"Saved best checkpoint -> {cp} (best ep={best_metrics['epoch']}, val_loss={best_metrics['val_loss']:.5f})")

    if curve_out:
        out_c = Path(curve_out)
        out_c.parent.mkdir(parents=True, exist_ok=True)
        out_c.write_text(json.dumps({"config": cfg, "best": best_metrics, "curve": curve}, indent=2), encoding="utf-8")

    return {"config": cfg, "best": best_metrics, "curve": curve}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--persp-mode", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--pyr-mode", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--cnt-mode", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--quiet-mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--hl-mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--triad-mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--siege-mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--bucket-mode", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--stm-out-split", action="store_true")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--act", choices=["crelu", "screlu", "pairwise"], default="screlu")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="Sparse FT weight decay (default 0.0)")
    ap.add_argument("--head-wd", type=float, default=1e-2, help="Dense output head weight decay")
    ap.add_argument("--opt", choices=["adamw", "ademamix", "sam", "sam_head"], default="adamw")
    ap.add_argument("--sam-rho", type=float, default=0.05, help="SAM perturbation radius rho")
    ap.add_argument("--sched", choices=["wsd", "cosine"], default="wsd")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lambda-wdl", type=float, default=0.5)
    ap.add_argument("--eval-scale-k", type=float, default=400.0)
    ap.add_argument("--qa", type=int, default=255)
    ap.add_argument("--qb", type=int, default=64)
    ap.add_argument("--scale-cp", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-json", default=None)
    ap.add_argument("--replay-data", default=None, help="Optional older-gen .rbin for replay mixing (train games only)")
    ap.add_argument("--replay-split-json", default=None)
    ap.add_argument("--replay-frac", type=float, default=0.0, help="Replay positions as fraction of primary train count")
    ap.add_argument("--rare-cv-mult", type=int, default=1, help="Train-only oversample multiplier for de_corpore/de_bonis/high-cap")
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--drop-captures", action="store_true")
    ap.add_argument("--drop-imm-proper", action="store_true")
    ap.add_argument("--save-ckpt", required=True)
    ap.add_argument("--curve-out", default=None)
    args = ap.parse_args()

    schema = FeatureSchema(
        persp_mode=args.persp_mode,
        pyr_mode=args.pyr_mode,
        cnt_mode=args.cnt_mode,
        quiet_mode=args.quiet_mode,
        bucket_mode=args.bucket_mode,
        stm_out_split=args.stm_out_split,
        hl_mode=args.hl_mode,
        triad_mode=args.triad_mode,
        siege_mode=args.siege_mode,
    )
    act = {"crelu": ACT_CRELU, "screlu": ACT_SCRELU, "pairwise": ACT_PAIRWISE}[args.act]
    train_model(
        data_path=args.data,
        schema=schema,
        hidden_size=args.hidden,
        activation=act,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.wd,
        head_wd=args.head_wd,
        lr_schedule=args.sched,
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
        optimizer_name=args.opt,
        sam_rho=args.sam_rho,
        wdl_lambda=args.lambda_wdl,
        eval_scale_k=args.eval_scale_k,
        qa=args.qa,
        qb=args.qb,
        scale_cp=args.scale_cp,
        seed=args.seed,
        split_json=args.split_json,
        replay_data_path=args.replay_data,
        replay_split_json=args.replay_split_json,
        replay_frac=args.replay_frac,
        rare_cv_mult=args.rare_cv_mult,
        max_records=args.max_records,
        drop_captures=args.drop_captures,
        drop_imm_proper=args.drop_imm_proper,
        save_ckpt=args.save_ckpt,
        curve_out=args.curve_out,
    )


if __name__ == "__main__":
    main()
