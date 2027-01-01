"""PyTorch Rithmomachia NNUE model + exact integer-quantized reference inference."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import (
    ACT_CRELU,
    ACT_PAIRWISE,
    ACT_SCRELU,
    FeatureSchema,
    GPUFeatureExtractor,
    PERSP_SINGLE,
)


class RithNNUE(nn.Module):
    """Shallow Stockfish/Bullet-style sparse FT -> (CReLU|SCReLU) -> OutputBuckets."""

    def __init__(
        self,
        schema: FeatureSchema,
        hidden_size: int = 256,
        activation: int = ACT_SCRELU,
        qa: int = 255,
        qb: int = 64,
        scale_cp: int = 400,
    ):
        super().__init__()
        assert hidden_size % 16 == 0 and 16 <= hidden_size <= 512
        self.schema = schema
        self.hidden_size = hidden_size
        self.activation = activation
        self.qa = qa
        self.qb = qb
        self.scale_cp = scale_cp
        self.num_features = schema.num_features
        self.num_persp = schema.num_persp
        self.num_buckets = schema.num_buckets

        # Extra frozen zero row at index num_features for padding_idx
        self.out_dim_per_persp = (hidden_size // 2) if activation == ACT_PAIRWISE else hidden_size
        self.ft_weight = nn.Parameter(torch.empty(self.num_features + 1, hidden_size))
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        self.out_weight = nn.Parameter(torch.empty(self.num_buckets, self.num_persp * self.out_dim_per_persp))
        self.out_bias = nn.Parameter(torch.zeros(self.num_buckets))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Small init keeps initial int16 accumulator values well centered inside [0, 1]
        std_ft = 1.0 / math.sqrt(max(32.0, 64.0 * self.hidden_size / 64.0))
        nn.init.normal_(self.ft_weight, mean=0.0, std=min(0.08, std_ft))
        with torch.no_grad():
            self.ft_weight[self.num_features].zero_()
        nn.init.zeros_(self.ft_bias)
        std_out = 1.0 / math.sqrt(self.num_persp * self.out_dim_per_persp)
        nn.init.normal_(self.out_weight, mean=0.0, std=std_out)
        nn.init.zeros_(self.out_bias)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        c = torch.clamp(x, 0.0, 1.0)
        if self.activation == ACT_PAIRWISE:
            half = self.hidden_size // 2
            return c[:, :half] * c[:, half:]
        return c * c if self.activation == ACT_SCRELU else c

    def _embed_sum(self, idx: torch.Tensor) -> torch.Tensor:
        # Strip padding indices via CSR offsets: exact 0.0 diff vs padded embedding_bag, >2x faster & ~2.2x less VRAM!
        valid = idx < self.num_features
        flat = idx[valid]
        cnt = valid.sum(dim=1)
        offsets = torch.empty(idx.shape[0], device=idx.device, dtype=torch.int64)
        offsets[0] = 0
        if idx.shape[0] > 1:
            offsets[1:] = cnt[:-1].cumsum(0)
        return F.embedding_bag(
            flat,
            self.ft_weight,
            offsets=offsets,
            mode="sum",
        ) + self.ft_bias

    def forward(
        self,
        feat_w: torch.Tensor,   # [B, K] int64
        feat_b: torch.Tensor | None,
        stm: torch.Tensor,      # [B] int64 (0=W, 1=B)
        buckets: torch.Tensor,  # [B] int64
    ) -> torch.Tensor:
        """Returns raw eval in normalized units (multiply by scale_cp for centipawns), STM POV."""
        acc_w = self._embed_sum(feat_w)
        if self.num_persp == 1:
            h = self._activate(acc_w)
        else:
            assert feat_b is not None
            acc_b = self._embed_sum(feat_b)
            is_b = (stm == 1).unsqueeze(1)
            acc_stm = torch.where(is_b, acc_b, acc_w)
            acc_nstm = torch.where(is_b, acc_w, acc_b)
            h = torch.cat([self._activate(acc_stm), self._activate(acc_nstm)], dim=1)

        w_b = self.out_weight[buckets]  # [B, num_persp * H]
        b_b = self.out_bias[buckets]    # [B]
        return (h * w_b).sum(dim=1) + b_b

    @torch.no_grad()
    def clamp_for_quantization(self) -> None:
        """Keep weights strictly inside int16/int32 safe ranges during training (QAT clipping)."""
        self.ft_weight[self.num_features].zero_()
        # Output weights must fit [-127/qb, +127/qb] so QA*w fits signed int16 during SCReLU
        w_max = 127.0 / float(self.qb)
        self.out_weight.clamp_(-w_max, w_max)
        # FT weights bounded so sum of ~100 active features never approaches int16 32767 / qa
        ft_max = min(1.5, 24000.0 / (float(self.qa) * 100.0))
        self.ft_weight.clamp_(-ft_max, ft_max)
        self.ft_bias.clamp_(-4.0, 4.0)
        self.out_bias.clamp_(-8.0, 8.0)

    @torch.no_grad()
    def quantize_tensors(self) -> Dict[str, np.ndarray]:
        ft_w = self.ft_weight[: self.num_features].detach().cpu().float().numpy()
        ft_b = self.ft_bias.detach().cpu().float().numpy()
        out_w = self.out_weight.detach().cpu().float().numpy()
        out_b = self.out_bias.detach().cpu().float().numpy()

        qa = float(self.qa)
        qb = float(self.qb)
        ft_w_q = np.clip(np.round(ft_w * qa), -32000, 32000).astype(np.int16)
        ft_b_q = np.clip(np.round(ft_b * qa), -32000, 32000).astype(np.int16)
        out_w_q = np.clip(np.round(out_w * qb), -127, 127).astype(np.int16)
        if self.activation == ACT_SCRELU:
            out_b_q = np.clip(np.round(out_b * (qa * qb)), -2000000000, 2000000000).astype(np.int32)
        else:
            out_b_q = np.clip(np.round(out_b * (qa * qb)), -2000000000, 2000000000).astype(np.int32)

        return {
            "ft_w_q": ft_w_q,
            "ft_b_q": ft_b_q,
            "out_w_q": out_w_q,
            "out_b_q": out_b_q,
        }

    @torch.no_grad()
    def eval_quantized_reference(
        self,
        extractor: GPUFeatureExtractor,
        recs: np.ndarray,
        batch_size: int = 2048,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Return (float_cp, quant_cp, max_abs_acc, overflow_count) matching C++ int math exactly."""
        q = self.quantize_tensors()
        ft_w_q = q["ft_w_q"].astype(np.int32)
        ft_b_q = q["ft_b_q"].astype(np.int32)
        out_w_q = q["out_w_q"].astype(np.int64)
        out_b_q = q["out_b_q"].astype(np.int64)

        N = len(recs)
        float_cp = np.zeros(N, dtype=np.float32)
        quant_cp = np.zeros(N, dtype=np.int32)
        max_abs_acc = 0
        overflow_count = 0
        win_clip = 30000 - 256 - 10

        device = self.ft_weight.device
        qa = self.qa
        qb = self.qb
        scale_cp = self.scale_cp
        cpu_ext = GPUFeatureExtractor(self.schema, torch.device("cpu"))

        self.eval()
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            sub = recs[start:end]
            sq_t = torch.from_numpy(sub["sq"].astype(np.int64))
            wp_t = torch.from_numpy(sub["w_pyr_mask"].astype(np.int64))
            bp_t = torch.from_numpy(sub["b_pyr_mask"].astype(np.int64))
            cb_t = torch.from_numpy(sub["cap_bodies"].astype(np.int64))
            cv_t = torch.from_numpy(sub["cap_value"].astype(np.int64))
            qc_t = torch.from_numpy(sub["quiet_clock"].astype(np.int64))
            stm_t = torch.from_numpy(sub["stm"].astype(np.int64))

            fw = cpu_ext.extract_batch(sq_t, wp_t, bp_t, cb_t, cv_t, qc_t, stm_t, 0)
            fb = cpu_ext.extract_batch(sq_t, wp_t, bp_t, cb_t, cv_t, qc_t, stm_t, 1) if self.num_persp == 2 else None
            bkt = cpu_ext.select_buckets(sq_t, cb_t, cv_t, stm_t)

            f_out = self.forward(
                fw.to(device),
                fb.to(device) if fb is not None else None,
                stm_t.to(device),
                bkt.to(device),
            )
            float_cp[start:end] = (f_out.detach().cpu().numpy() * scale_cp).astype(np.float32)

            fw_np = fw.numpy()
            fb_np = fb.numpy() if fb is not None else None
            stm_np = stm_t.numpy()
            bkt_np = bkt.numpy()
            pad = cpu_ext.pad_idx

            for i in range(end - start):
                idx0 = fw_np[i]
                idx0 = idx0[idx0 < pad]
                acc0 = ft_b_q + ft_w_q[idx0].sum(axis=0)
                peak0 = int(np.max(np.abs(acc0)))
                if peak0 > max_abs_acc:
                    max_abs_acc = peak0
                if peak0 >= 32767:
                    overflow_count += 1
                acc0 = acc0.astype(np.int16).astype(np.int64)

                if self.num_persp == 2:
                    idx1 = fb_np[i]
                    idx1 = idx1[idx1 < pad]
                    acc1 = ft_b_q + ft_w_q[idx1].sum(axis=0)
                    peak1 = int(np.max(np.abs(acc1)))
                    if peak1 > max_abs_acc:
                        max_abs_acc = peak1
                    if peak1 >= 32767:
                        overflow_count += 1
                    acc1 = acc1.astype(np.int16).astype(np.int64)
                    if stm_np[i] == 0:
                        vec = np.concatenate([acc0, acc1])
                    else:
                        vec = np.concatenate([acc1, acc0])
                else:
                    vec = acc0

                a = np.clip(vec, 0, qa)
                w = out_w_q[bkt_np[i]]
                b = out_b_q[bkt_np[i]]
                if self.activation == ACT_PAIRWISE:
                    half = self.hidden_size // 2
                    if self.num_persp == 2:
                        a1 = np.clip(np.concatenate([vec[:half], vec[self.hidden_size:self.hidden_size + half]]), 0, qa)
                        a2 = np.clip(np.concatenate([vec[half:self.hidden_size], vec[self.hidden_size + half:]]), 0, qa)
                    else:
                        a1 = np.clip(vec[:half], 0, qa)
                        a2 = np.clip(vec[half:], 0, qa)
                    tot = int(np.sum((a1 * w) * a2))
                    num = (tot + b * qa) * scale_cp
                    den = qa * qa * qb
                    cp = -(abs(num) // den) if num < 0 else (num // den)
                elif self.activation == ACT_SCRELU:
                    tot = int(np.sum((a * w) * a))
                    num = (tot + b * qa) * scale_cp
                    den = qa * qa * qb
                    cp = -(abs(num) // den) if num < 0 else (num // den)
                else:
                    tot = int(np.sum(a * w))
                    num = (tot + b) * scale_cp
                    den = qa * qb
                    cp = -(abs(num) // den) if num < 0 else (num // den)
                if cp > win_clip:
                    cp = win_clip
                elif cp < -win_clip:
                    cp = -win_clip
                quant_cp[start + i] = cp

        return float_cp, quant_cp, max_abs_acc, overflow_count
