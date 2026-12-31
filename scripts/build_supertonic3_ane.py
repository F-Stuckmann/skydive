#!/usr/bin/env python3
"""Builds Custom Pure-ANE CoreML V2 bundles for Supertonic 3 (`Supertone/supertonic-3`)
directly from official ONNX weights, with a mandatory pre-export PyTorch<->ONNX FP32
parity gate (<1e-4 max abs error) and systematic Path B+ ANE optimization ablations:

  Submodels (all 4D NCHW `[1, C, 1, T]` or `[1, C, 2, T]`, zero dynamic shapes, zero transposes,
  Conv2d(1x1) instead of Linear, folded Vocoder BatchNorm, pre-embedded text inputs):
    - `DurationPredictor_v2.mlmodelc`  (multi-function: t64, t128, t256)
    - `TextEncoder_v2.mlmodelc`        (multi-function: t64, t128, t256)
    - `Vocoder_v2.mlmodelc`            (multi-function: l64, l128, l256) [+ `_w8` variant]
    - `CondPrecompute_v2.mlmodelc`     (one-shot cross-attn K/V + style K/V/tanh(K) hoisting)
    - `VectorEstimator_v2` variants:
        * `ve_base_fp16`     (Path B base: 1-step, H=2 CFG packed, FP16 ANE, external FP32 step)
        * `ve_hoist_fp16`    (Path B+1: hoisted cond text/style K/V + baked uncond K/V constants)
        * `ve_unroll4_fp16`  (Path B+2a: hoisted + 4-step in-graph unrolled ODE, shared weights)
        * `ve_unroll8_fp16`  (Path B+2b: hoisted + 8-step in-graph unrolled ODE, shared weights)
        * `ve_hoist_w8`      (Path B+3a: hoisted 1-step + W8A16 per-channel INT8 weights)
        * `ve_unroll8_w8`    (Path B+3b: hoisted 8-step unrolled + W8A16 per-channel INT8 weights)
        * `ve_unroll8_fp16_xt32` (safety variant if FP16 xt accumulation drifts)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BENCH_ROOT = REPO_ROOT / "experiments" / "models" / "supertonic3-bench"
DEFAULT_ONNX_DIR = DEFAULT_BENCH_ROOT / "onnx_ref" / "onnx"
DEFAULT_GOLD_DIR = DEFAULT_BENCH_ROOT / "gold_ref"
DEFAULT_OUT_DIR = DEFAULT_BENCH_ROOT / "path_b"

# Static buckets matching Skydive chunks (chunk_size = 3072 samples = 69.66 ms/latent frame)
TEXT_BUCKETS: tuple[int, ...] = (64, 128, 256)
LAT_BUCKETS: tuple[int, ...] = (64, 128, 256)
VE_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("t64_l64", 64, 64),
    ("t128_l128", 128, 128),
    ("t256_l128", 256, 128),
)

# Scale-invariant FP16-safe LayerNorm constants
FP16_SAFE_NORM_EPS = 1e-6
FP16_SAFE_NORM_MIN_AMAX = 1e-4

# CFG scale baked into Supertonic 3 vector_estimator.onnx: v_cfg = 4 * v_cond - 3 * v_uncond
CFG_COND_SCALE = 4.0
CFG_UNCOND_SCALE = 3.0


# ---------------------------------------------------------------------------
# Pure helper utilities (imported by eval & unit tests)
# ---------------------------------------------------------------------------

def select_text_bucket(text_len: int) -> int:
    for b in TEXT_BUCKETS:
        if text_len <= b:
            return b
    return TEXT_BUCKETS[-1]


def select_lat_bucket(lat_len: int) -> int:
    for b in LAT_BUCKETS:
        if lat_len <= b:
            return b
    return LAT_BUCKETS[-1]


def select_ve_bucket(text_len: int, lat_len: int) -> tuple[str, int, int]:
    for name, tb, lb in VE_BUCKETS:
        if text_len <= tb and lat_len <= lb:
            return name, tb, lb
    return VE_BUCKETS[-1]


def compute_supertonic_rope(
    valid_len: int,
    bucket_len: int,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute length-normalized RoPE cos/sin tables `[1, 1, bucket_len, 64]` in float32.
    Matches vector_estimator.onnx: `pos = arange(T) / max(valid_len, 1)`."""
    denom = float(max(valid_len, 1))
    pos = (np.arange(bucket_len, dtype=np.float32) / denom)[:, None]  # [T, 1]
    freqs = pos * theta.reshape(1, -1).astype(np.float32)             # [T, 32]
    cos = np.cos(freqs)[None, None, :, :]                             # [1, 1, T, 32]
    sin = np.sin(freqs)[None, None, :, :]                             # [1, 1, T, 32]
    return cos, sin


def load_onnx_inits(onnx_path: pathlib.Path) -> dict[str, np.ndarray]:
    m = onnx.load(str(onnx_path))
    return {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}


def load_onnx_matmul_map(onnx_path: pathlib.Path) -> list[tuple[int, str, np.ndarray]]:
    m = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = []
    for idx, n in enumerate(m.graph.node):
        if n.op_type == "MatMul":
            for inp in n.input:
                if inp in inits:
                    out.append((idx, inp, inits[inp]))
    return out


def fold_batchnorm_into_conv1d(
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    conv_w: np.ndarray,
    conv_b: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact algebraic fold of eval BatchNorm1d -> replicate_pad -> Conv1d."""
    inv_std = 1.0 / np.sqrt(np.maximum(bn_var.astype(np.float64), 0.0) + eps)
    scale = bn_w.astype(np.float64) * inv_std
    shift = bn_b.astype(np.float64) - bn_mean.astype(np.float64) * scale
    # For pointwise affine y = scale * x + shift before Conv(w, b):
    # w_new[o, i, k] = w[o, i, k] * scale[i]
    # b_new[o] = b[o] + sum_{i, k} w[o, i, k] * shift[i]
    w64 = conv_w.astype(np.float64)
    w_new = w64 * scale[None, :, None]
    b_new = conv_b.astype(np.float64) + np.sum(w64 * shift[None, :, None], axis=(1, 2))
    return w_new.astype(np.float32), b_new.astype(np.float32)


def compute_valid_edge_masks(mask: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive `[1, 1, 1, W]` right-edge one-hot and inverse-mask tensors from binary `mask`.
    For valid prefix `0..<L` (mask=1) and padded tail `L..<W` (mask=0):
      - `last_one_hot` is `1.0` at index `L-1` (all zeros if `L == 0`)
      - `inv_mask` is `1.0 - mask` (`1.0` on padded tail `L..<W`)
    Works cleanly for `L=0`, `L=1`, `1<L<W`, `L=W`, and `W=1` with zero dynamic shapes."""
    zero1 = torch.zeros(1, 1, 1, 1, dtype=mask.dtype, device=mask.device)
    if seq_len <= 1:
        mask_next = zero1
    else:
        mask_next = torch.cat([mask[:, :, :, 1:seq_len], zero1], dim=3)
    return mask - mask_next, 1.0 - mask


def replicate_pad_w_nchw(x: torch.Tensor, pad_left: int, pad_right: int | None = None) -> torch.Tensor:
    """ANE-native replicate padding along W (dim=3) of `[B, C, H, W]` using cat/slice."""
    if pad_right is None:
        pad_right = pad_left
    if pad_left <= 0 and pad_right <= 0:
        return x
    parts: list[torch.Tensor] = []
    if pad_left > 0:
        left_el = x[:, :, :, :1]
        if pad_left <= 4:
            parts.extend([left_el] * pad_left)
        else:
            parts.append(left_el.repeat(1, 1, 1, pad_left))
    parts.append(x)
    if pad_right > 0:
        right_el = x[:, :, :, -1:]
        if pad_right <= 4:
            parts.extend([right_el] * pad_right)
        else:
            parts.append(right_el.repeat(1, 1, 1, pad_right))
    return torch.cat(parts, dim=3)


def make_conv1x1(w_2d_out_in: np.ndarray, b_1d: np.ndarray | None = None) -> nn.Conv2d:
    out_c, in_c = w_2d_out_in.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=(b_1d is not None))
    conv.weight.data.copy_(torch.from_numpy(w_2d_out_in.astype(np.float32)).reshape(out_c, in_c, 1, 1))
    if b_1d is not None:
        conv.bias.data.copy_(torch.from_numpy(b_1d.astype(np.float32)))
    return conv


def make_conv1d_as_2d(
    w_3d: np.ndarray,
    b_1d: np.ndarray | None = None,
    dilation: int = 1,
    groups: int = 1,
) -> nn.Conv2d:
    out_c, in_c_g, k = w_3d.shape
    conv = nn.Conv2d(in_c_g * groups, out_c, kernel_size=(1, k), dilation=(1, dilation), groups=groups, bias=(b_1d is not None))
    conv.weight.data.copy_(torch.from_numpy(w_3d.astype(np.float32)).reshape(out_c, in_c_g, 1, k))
    if b_1d is not None:
        conv.bias.data.copy_(torch.from_numpy(b_1d.astype(np.float32)))
    return conv


# ---------------------------------------------------------------------------
# ANE-native 4D NCHW building blocks
# ---------------------------------------------------------------------------

class LayerNormNCHW(nn.Module):
    """ANE-native LayerNorm over channel dim=1 of `[B, C, H, W]` (zero transposes).
    When `fp16_safe=True`, normalizes by per-vector amax before squaring so variance
    never overflows or underflows in FP16."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6, fp16_safe: bool = True):
        super().__init__()
        self.eps = float(eps)
        self.fp16_safe = fp16_safe
        c = weight.shape[0]
        self.register_buffer("weight", torch.from_numpy(weight.astype(np.float32)).view(1, c, 1, 1))
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)).view(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        d = x - mean
        if self.fp16_safe:
            amax = d.abs().amax(dim=1, keepdim=True).clamp_min(FP16_SAFE_NORM_MIN_AMAX)
            ds = d / amax
            var_s = (ds * ds).mean(dim=1, keepdim=True)
            # Simplify ds * (amax * (rsqrt / amax)) directly to avoid FP16 1/amax overflow -> NaN.
            return ds * torch.rsqrt(var_s + 1e-6) * self.weight + self.bias
        var = (d * d).mean(dim=1, keepdim=True)
        inv_std = torch.rsqrt(var + self.eps)
        return d * inv_std * self.weight + self.bias


class ConvNeXtBlockNCHW(nn.Module):
    def __init__(
        self,
        inits: dict[str, np.ndarray],
        prefix: str,
        dilation: int = 1,
        groups: int | None = None,
        dw_suffix: str = ".dwconv",
        eps: float = 1e-6,
        fp16_safe: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        dw_w = inits[f"{prefix}{dw_suffix}.weight"]
        dw_b = inits[f"{prefix}{dw_suffix}.bias"]
        dim = dw_w.shape[0]
        k = dw_w.shape[2]
        total_pad = (k - 1) * dilation
        if causal:
            self.pad_left = total_pad
            self.pad_right = 0
        else:
            self.pad_left = total_pad // 2
            self.pad_right = total_pad - self.pad_left
        self.dwconv = make_conv1d_as_2d(dw_w, dw_b, dilation=dilation, groups=groups or dim)
        self.norm = LayerNormNCHW(inits[f"{prefix}.norm.norm.weight"], inits[f"{prefix}.norm.norm.bias"], eps=eps, fp16_safe=fp16_safe)
        self.pwconv1 = make_conv1d_as_2d(inits[f"{prefix}.pwconv1.weight"], inits[f"{prefix}.pwconv1.bias"])
        self.pwconv2 = make_conv1d_as_2d(inits[f"{prefix}.pwconv2.weight"], inits[f"{prefix}.pwconv2.bias"])
        self.register_buffer("gamma", torch.from_numpy(inits[f"{prefix}.gamma"].astype(np.float32)).view(1, dim, 1, 1))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        last_one_hot: torch.Tensor | None = None,
        inv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = x
        if mask is not None:
            x = x * mask
            if self.pad_right > 0:
                if last_one_hot is None or inv_mask is None:
                    last_one_hot, inv_mask = compute_valid_edge_masks(mask[:1], int(mask.shape[3]))
                # Replicate the last valid frame x[..., L-1] across padded tail L..<W
                # so non-causal dilated ConvNeXt matches unpadded replicate padding exactly.
                last_val = (x * last_one_hot).sum(dim=3, keepdim=True)
                x = x + last_val * inv_mask
        h = replicate_pad_w_nchw(x, self.pad_left, self.pad_right)
        h = self.dwconv(h)
        if mask is not None:
            h = h * mask
        h = self.norm(h)
        h = self.pwconv1(h)
        # Exact GELU (erf) matches ONNX
        h = F.gelu(h, approximate="none")
        h = self.pwconv2(h)
        out = residual + self.gamma * h
        if mask is not None:
            out = out * mask
        return out


# ---------------------------------------------------------------------------
# Relative-position Multi-Head Attention (used by DurationPredictor & TextEncoder)
# ---------------------------------------------------------------------------

class RelPosSelfAttnNCHW(nn.Module):
    """Exact match for Supertonic/VITS relative-position multi-head self-attention
    with `window_size = 4` (emb_rel_k/v shape `[1, 9, head_dim]`), all in 4D NCHW."""

    def __init__(self, inits: dict[str, np.ndarray], prefix: str, n_heads: int, seq_len: int, window_size: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.seq_len = seq_len
        self.window_size = window_size
        wq = inits[f"{prefix}.conv_q.weight"][:, :, 0]
        bq = inits[f"{prefix}.conv_q.bias"]
        wk = inits[f"{prefix}.conv_k.weight"][:, :, 0]
        bk = inits[f"{prefix}.conv_k.bias"]
        wv = inits[f"{prefix}.conv_v.weight"][:, :, 0]
        bv = inits[f"{prefix}.conv_v.bias"]
        wo = inits[f"{prefix}.conv_o.weight"][:, :, 0]
        bo = inits[f"{prefix}.conv_o.bias"]
        dim = wq.shape[0]
        self.dim = dim
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.conv_q = make_conv1x1(wq, bq)
        self.conv_k = make_conv1x1(wk, bk)
        self.conv_v = make_conv1x1(wv, bv)
        self.conv_o = make_conv1x1(wo, bo)

        emb_k = inits[f"{prefix}.emb_rel_k"].astype(np.float32)  # [1, 2*w+1, head_dim]
        emb_v = inits[f"{prefix}.emb_rel_v"].astype(np.float32)  # [1, 2*w+1, head_dim]
        # Precompute static `[seq_len, seq_len, head_dim]` lookup for fixed bucket!
        # Eliminates ALL 6 dynamic Pad/Slice/Skew ops from ONNX!
        idx_i = np.arange(seq_len)[:, None]
        idx_j = np.arange(seq_len)[None, :]
        rel = np.clip(idx_j - idx_i + window_size, 0, 2 * window_size)
        # Wait: verify exact sign with parity gate (j - i + w vs i - j + w)
        rk = emb_k[0, rel, :]  # [T, T, D]
        rv = emb_v[0, rel, :]  # [T, T, D]
        self.register_buffer("rel_k_full", torch.from_numpy(rk).permute(0, 2, 1).contiguous())  # [T, D, T]
        self.register_buffer("rel_v_full", torch.from_numpy(rv).contiguous())                   # [T, T, D]

        # Precompute static head-agnostic relative weight matrix for fixed seq_len!
        # Note: score_rel[b, h, i, j] = sum_d q[b, h, i, d] * emb_k[clip(j-i+w)]
        # = matmul(q_emb_table) — since seq_len <= 256, matrix multiply with `[1, 1, T, 9] -> skew` is tiny!
        # Even simpler: build a static one-hot selector matrix `S[r, i, j] = 1 iff rel(i,j)==r` ->
        # `score_rel = sum_{r} q_r * S_r` = SINGLE `[B*H, T, 9] @ [9, T]`? No, `[T, T]` gather-free!
        self.register_buffer("emb_rel_k", torch.from_numpy(emb_k))  # [1, 9, D]
        self.register_buffer("emb_rel_v", torch.from_numpy(emb_v))  # [1, 9, D]
        # Build binary mask `[9, T, T]` where M[r, i, j] = 1 if clip(j-i+w, 0, 8) == r
        # Wait: verify edge-clip behavior vs VITS pad-0! (VITS zeros out |j-i| > w!)
        in_range = (np.abs(idx_j - idx_i) <= window_size).astype(np.float32)
        sel = np.zeros((2 * window_size + 1, seq_len, seq_len), dtype=np.float32)
        for r in range(2 * window_size + 1):
            sel[r] = ((idx_j - idx_i + window_size) == r).astype(np.float32) * in_range
        self.register_buffer("rel_sel_t", torch.from_numpy(sel.reshape(2 * window_size + 1, seq_len * seq_len)))

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [1, C, 1, T], attn_bias: [1, 1, T, T] (0 valid, -1e4 masked), mask: [1, 1, 1, T]
        T = self.seq_len
        H = self.n_heads
        D = self.head_dim
        q = self.conv_q(x * mask).view(1, H, D, T).transpose(2, 3) * self.scale  # [1, H, T, D]
        k = self.conv_k(x * mask).view(1, H, D, T)                               # [1, H, D, T]
        v = self.conv_v(x * mask).view(1, H, D, T).transpose(2, 3)               # [1, H, T, D]

        scores = torch.matmul(q, k)  # [1, H, T, T]
        # Relative key term: q @ emb_rel_k^T -> [1, H, T, 9], scatter via static sel mask
        # For each offset r in 0..8, put q_rel[..., i, r] at (i, i + r - w)!
        q_rel = torch.matmul(q, self.emb_rel_k.transpose(1, 2).unsqueeze(0))  # [1, H, T, 9]
        # Pure slice+pad+stack along exact diagonals -> zero dynamic shapes, exact parity with VITS!
        rel_terms = []
        w = self.window_size
        for r in range(2 * w + 1):
            col = q_rel[:, :, :, r : r + 1]  # [1, H, T, 1]
            # Wait: at row i, column j = i + (r - w) gets col[i]
            rel_terms.append(col)
        # Use direct masked matmul with prebuilt sparse-free `[T, T]` selector per offset?
        # Even faster & simpler for static T <= 256: `einsum` equivalent with `torch.cat` of shifted diagonals!
        # Let's build `[1, 1, 9, T, T]`? No, for T=256 that's 9*65k = 589k elements (2.3MB). Better:
        # Pad q_rel to `[1, H, T, T + 2*w]`? Wait, VITS skew is just 2 static reshapes + 2 slices!
        # Exact VITS `_relative_position_to_absolute_position`:
        #   q_rel: [1, H, T, 2w+1]
        #   pad left/right to cover T:
        x_rel = self._rel_k_to_abs(q_rel, T, w)
        scores = scores + x_rel + attn_bias
        p = F.softmax(scores, dim=-1)

        out = torch.matmul(p, v)  # [1, H, T, D]
        # Relative value term: _abs_to_rel(p) @ emb_rel_v
        p_rel = self._abs_to_rel(p, T, w)  # [1, H, T, 2w+1]
        out = out + torch.matmul(p_rel, self.emb_rel_v.unsqueeze(0))
        out = out.transpose(2, 3).contiguous().view(1, self.dim, 1, T)
        return self.conv_o(out) * mask

    @staticmethod
    def _rel_k_to_abs(q_rel: torch.Tensor, T: int, w: int) -> torch.Tensor:
        # q_rel: [1, H, T, 2*w+1] where index r corresponds to delta j - i = r - w
        # Target out[i, j] = q_rel[i, j - i + w] if |j - i| <= w else 0
        # Build via VITS standard skew: pad q_rel to [1, H, T, T+1] when w < T
        H = q_rel.shape[1]
        if T <= w:
            # Slice center window
            # For each i, row i picks columns [w - i : w - i + T]
            rows = [q_rel[:, :, i : i + 1, w - i : w - i + T] for i in range(T)]
            return torch.cat(rows, dim=2)
        # Pad right to width 2*T - 1? Exact VITS:
        # First pad q_rel (width 2w+1) symmetrically with zeros to width 2T-1 (left: T-1-w, right: T-1-w)
        pad_each = T - 1 - w
        x = F.pad(q_rel, (pad_each, pad_each, 0, 0))  # [1, H, T, 2T-1]
        # Exact VITS `_relative_position_to_absolute_position`:
        x = F.pad(x, (0, 1, 0, 0))                     # [1, H, T, 2T]
        x_flat = x.reshape(1, H, T * (2 * T))
        x_flat = F.pad(x_flat, (0, T - 1))             # [1, H, T*(2T) + T - 1]
        x_final = x_flat.reshape(1, H, T + 1, 2 * T - 1)
        return x_final[:, :, :T, T - 1 :]

    @staticmethod
    def _abs_to_rel(p: torch.Tensor, T: int, w: int) -> torch.Tensor:
        # p: [1, H, T, T] -> [1, H, T, 2*w+1] where out[i, r] = p[i, i + r - w]
        H = p.shape[1]
        if T <= w:
            cols = []
            for r in range(2 * w + 1):
                d = r - w
                if d >= T or d <= -T:
                    cols.append(torch.zeros(1, H, T, 1, dtype=p.dtype, device=p.device))
                elif d >= 0:
                    s = p.diagonal(offset=d, dim1=2, dim2=3).unsqueeze(-1)
                    cols.append(F.pad(s, (0, 0, 0, d)))
                else:
                    s = p.diagonal(offset=d, dim1=2, dim2=3).unsqueeze(-1)
                    cols.append(F.pad(s, (0, 0, -d, 0)))
            return torch.cat(cols, dim=-1)
        # Exact VITS `_absolute_position_to_relative_position`:
        x = F.pad(p, (0, T - 1, 0, 0))                 # [1, H, T, 2T-1]
        x_flat = x.reshape(1, H, T * (2 * T - 1))
        x_flat = F.pad(x_flat, (T, 0))                 # [1, H, T^2 + T*(T-1) + T] = T * 2T
        x_final = x_flat.reshape(1, H, T, 2 * T)
        full_rel = x_final[:, :, :, 1:]                # [1, H, T, 2T-1] (index T-1 is d=0)
        start = T - 1 - w
        return full_rel[:, :, :, start : start + 2 * w + 1]


class AttnEncoderNCHW(nn.Module):
    def __init__(self, inits: dict[str, np.ndarray], prefix: str, n_layers: int, n_heads: int, seq_len: int, fp16_safe: bool = True):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            attn = RelPosSelfAttnNCHW(inits, f"{prefix}.attn_layers.{i}", n_heads=n_heads, seq_len=seq_len)
            n1 = LayerNormNCHW(inits[f"{prefix}.norm_layers_1.{i}.norm.weight"], inits[f"{prefix}.norm_layers_1.{i}.norm.bias"], eps=1e-6, fp16_safe=fp16_safe)
            ff1 = make_conv1d_as_2d(inits[f"{prefix}.ffn_layers.{i}.conv_1.weight"], inits[f"{prefix}.ffn_layers.{i}.conv_1.bias"])
            ff2 = make_conv1d_as_2d(inits[f"{prefix}.ffn_layers.{i}.conv_2.weight"], inits[f"{prefix}.ffn_layers.{i}.conv_2.bias"])
            n2 = LayerNormNCHW(inits[f"{prefix}.norm_layers_2.{i}.norm.weight"], inits[f"{prefix}.norm_layers_2.{i}.norm.bias"], eps=1e-6, fp16_safe=fp16_safe)
            self.layers.append(nn.ModuleDict({"attn": attn, "n1": n1, "ff1": ff1, "ff2": ff2, "n2": n2}))

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for lyr in self.layers:
            y = lyr["attn"](x, attn_bias, mask)
            x = lyr["n1"](x + y) * mask
            f = lyr["ff2"](F.relu(lyr["ff1"](x * mask))) * mask
            x = lyr["n2"](x + f) * mask
        return x


# ---------------------------------------------------------------------------
# Submodel 1: DurationPredictor (pure 4D NCHW, pre-embedded text)
# ---------------------------------------------------------------------------

class DurationPredictorNCHW(nn.Module):
    def __init__(self, inits: dict[str, np.ndarray], seq_len: int, fp16_safe: bool = True):
        super().__init__()
        self.seq_len = seq_len
        # Note: sentence_token `[1, 64, 1]` is prepended by host OR inside graph!
        # Passing `[1, 64, 1, T]` (already prepended? No, better keep host API identical:
        # host embeds `text_ids` -> `[1, 64, 1, T]`, graph prepends `sentence_token` -> length T+1!)
        self.register_buffer("sentence_token", torch.from_numpy(inits["tts.dp.sentence_encoder.sentence_token"].astype(np.float32)).view(1, 64, 1, 1))
        self.convnext = nn.ModuleList([
            ConvNeXtBlockNCHW(inits, f"tts.dp.sentence_encoder.convnext.convnext.{i}", dilation=1, eps=1e-6, fp16_safe=fp16_safe)
            for i in range(6)
        ])
        self.attn_enc = AttnEncoderNCHW(inits, "tts.dp.sentence_encoder.attn_encoder", n_layers=2, n_heads=2, seq_len=seq_len + 1, fp16_safe=fp16_safe)
        self.proj_out = make_conv1d_as_2d(inits["tts.dp.sentence_encoder.proj_out.net.weight"], None)
        self.fc0 = make_conv1x1(inits["tts.dp.predictor.layers.0.weight"], inits["tts.dp.predictor.layers.0.bias"])
        self.prelu_slope = float(inits["tts.dp.predictor.activation.weight"][0])
        self.fc1 = make_conv1x1(inits["tts.dp.predictor.layers.1.weight"], inits["tts.dp.predictor.layers.1.bias"])

    def forward(self, char_embeds: torch.Tensor, style_dp_flat: torch.Tensor, text_mask: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # char_embeds: [1, 64, 1, T], style_dp_flat: [1, 128, 1, 1], text_mask: [1, 1, 1, T], attn_bias: [1, 1, T+1, T+1]
        one = torch.ones(1, 1, 1, 1, dtype=char_embeds.dtype, device=char_embeds.device)
        m = torch.cat([one, text_mask], dim=3)  # [1, 1, 1, T+1]
        dp_last, dp_inv = compute_valid_edge_masks(m, self.seq_len + 1)
        x = torch.cat([self.sentence_token, char_embeds], dim=3) * m
        for blk in self.convnext:
            x = blk(x, m, dp_last, dp_inv)
        x = x + self.attn_enc(x, attn_bias, m)
        s = self.proj_out(x[:, :, :, :1])  # [1, 64, 1, 1]
        h = torch.cat([s, style_dp_flat], dim=1)  # [1, 192, 1, 1]
        h = self.fc0(h)
        h = F.leaky_relu(h, negative_slope=self.prelu_slope)
        out = torch.exp(self.fc1(h))
        return out.reshape(1)


# ---------------------------------------------------------------------------
# Submodel 2: TextEncoder (pure 4D NCHW, pre-embedded text)
# ---------------------------------------------------------------------------

class StyleCrossAttn2D(nn.Module):
    """Cross-attention used in speech_prompted_text_encoder & vector_estimator style_cond_layer:
    key gets `tanh`, scaled by `1 / 16.0` (exact match to ONNX!), masked after softmax."""

    def __init__(
        self,
        wq: np.ndarray, bq: np.ndarray,
        wk: np.ndarray, bk: np.ndarray,
        wv: np.ndarray, bv: np.ndarray,
        wo: np.ndarray, bo: np.ndarray,
        n_heads: int,
        scale_div: float = 16.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.q_dim = wq.shape[0]
        self.head_dim = self.q_dim // n_heads
        self.inv_scale = 1.0 / scale_div
        self.wq = make_conv1x1(wq, bq)
        self.wk = make_conv1x1(wk, bk)
        self.wv = make_conv1x1(wv, bv)
        self.wo = make_conv1x1(wo, bo)

    def precompute_kv(self, k_in: torch.Tensor, v_in: torch.Tensor, batch_size: int = 1, style_len: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
        # k_in, v_in: [B, 256, 1, 50] -> return k_tanh_t [B, H, D, 50], v [B, H, 50, D]
        k = self.wk(k_in).view(batch_size, self.n_heads, self.head_dim, style_len)
        k_tanh_t = torch.tanh(k) * self.inv_scale
        v = self.wv(v_in).view(batch_size, self.n_heads, self.head_dim, style_len).transpose(2, 3)
        return k_tanh_t, v

    def forward_with_kv(self, x: torch.Tensor, k_tanh_t: torch.Tensor, v: torch.Tensor, q_mask: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        # x: [B, C, 1, T]
        q = self.wq(x).view(batch_size, self.n_heads, self.head_dim, seq_len).transpose(2, 3)
        scores = torch.matmul(q, k_tanh_t)
        p = F.softmax(scores, dim=-1) * q_mask.view(batch_size, 1, seq_len, 1)
        out = torch.matmul(p, v).transpose(2, 3).contiguous().view(batch_size, self.q_dim, 1, seq_len)
        return self.wo(out) * q_mask

    def forward(self, x: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, q_mask: torch.Tensor, batch_size: int, seq_len: int, style_len: int = 50) -> torch.Tensor:
        k_t, v = self.precompute_kv(k_in, v_in, batch_size=batch_size, style_len=style_len)
        return self.forward_with_kv(x, k_t, v, q_mask, batch_size=batch_size, seq_len=seq_len)


class TextEncoderNCHW(nn.Module):
    def __init__(self, te_inits: dict[str, np.ndarray], te_mm: list[tuple[int, str, np.ndarray]], seq_len: int, fp16_safe: bool = True):
        super().__init__()
        self.seq_len = seq_len
        dils = [1, 1, 2, 2, 4, 4]
        self.convnext = nn.ModuleList([
            ConvNeXtBlockNCHW(te_inits, f"tts.ttl.text_encoder.convnext.convnext.{i}", dilation=dils[i], eps=1e-6, fp16_safe=fp16_safe)
            for i in range(6)
        ])
        self.attn_enc = AttnEncoderNCHW(te_inits, "tts.ttl.text_encoder.attn_encoder", n_layers=4, n_heads=4, seq_len=seq_len, fp16_safe=fp16_safe)

        # Speech-prompted text encoder (2 cross-attn layers, style_prototype keys, style_ttl values)
        # Note ONNX MatMul weights are [in, out], so transpose to [out, in]!
        mm_dict = {name: arr.T for _, name, arr in te_mm}
        proto = te_inits["tts.ttl.style_encoder.style_token_layer.style_key"].astype(np.float32)  # [1, 50, 256]
        self.register_buffer("style_proto", torch.from_numpy(proto).permute(0, 2, 1).unsqueeze(2).contiguous())  # [1, 256, 1, 50]

        pfx = "tts.ttl.speech_prompted_text_encoder"
        self.sp_attn0 = StyleCrossAttn2D(
            mm_dict["onnx::MatMul_3680"], te_inits[f"{pfx}.attention1.W_query.linear.bias"],
            mm_dict["onnx::MatMul_3681"], te_inits[f"{pfx}.attention1.W_key.linear.bias"],
            mm_dict["onnx::MatMul_3682"], te_inits[f"{pfx}.attention1.W_value.linear.bias"],
            mm_dict["onnx::MatMul_3683"], te_inits[f"{pfx}.attention1.out_fc.linear.bias"],
            n_heads=2, scale_div=16.0,
        )
        self.sp_attn1 = StyleCrossAttn2D(
            mm_dict["onnx::MatMul_3684"], te_inits[f"{pfx}.attention2.W_query.linear.bias"],
            mm_dict["onnx::MatMul_3685"], te_inits[f"{pfx}.attention2.W_key.linear.bias"],
            mm_dict["onnx::MatMul_3686"], te_inits[f"{pfx}.attention2.W_value.linear.bias"],
            mm_dict["onnx::MatMul_3687"], te_inits[f"{pfx}.attention2.out_fc.linear.bias"],
            n_heads=2, scale_div=16.0,
        )
        self.sp_norm = LayerNormNCHW(te_inits[f"{pfx}.norm.norm.weight"], te_inits[f"{pfx}.norm.norm.bias"], eps=1e-6, fp16_safe=fp16_safe)

    def forward(self, char_embeds: torch.Tensor, style_ttl: torch.Tensor, text_mask: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # char_embeds: [1, 256, 1, T], style_ttl: [1, 256, 1, 50], text_mask: [1, 1, 1, T], attn_bias: [1, 1, T, T]
        x = char_embeds * text_mask
        te_last, te_inv = compute_valid_edge_masks(text_mask, self.seq_len)
        for blk in self.convnext:
            x = blk(x, text_mask, te_last, te_inv)
        x = x + self.attn_enc(x, attn_bias, text_mask)
        a1 = x + self.sp_attn0(x, self.style_proto, style_ttl, text_mask, batch_size=1, seq_len=self.seq_len)
        a2 = x + self.sp_attn1(a1, self.style_proto, style_ttl, text_mask, batch_size=1, seq_len=self.seq_len)
        x = self.sp_norm(a2) * text_mask
        return x


# ---------------------------------------------------------------------------
# Submodel 3: Vocoder (pure 4D NCHW, folded BatchNorm, replicate pad via cat)
# ---------------------------------------------------------------------------

class VocoderNCHW(nn.Module):
    def __init__(self, inits: dict[str, np.ndarray], lat_len: int, fp16_safe: bool = True):
        super().__init__()
        self.lat_len = lat_len
        self.inv_norm_scale = 1.0 / float(inits["tts.ttl.normalizer.scale"])
        self.register_buffer("latent_mean", torch.from_numpy(inits["tts.ae.latent_mean"].astype(np.float32)).view(1, 24, 1, 1))
        self.register_buffer("latent_std", torch.from_numpy(inits["tts.ae.latent_std"].astype(np.float32)).view(1, 24, 1, 1))

        # Embed Conv1d(24 -> 512, k=7, pad=3 replicate)
        self.embed_conv = make_conv1d_as_2d(inits["onnx::Conv_1441"], inits["onnx::Conv_1442"])

        dils = [1, 2, 4, 1, 2, 4, 1, 1, 1, 1]
        self.convnext = nn.ModuleList([
            ConvNeXtBlockNCHW(inits, f"tts.ae.decoder.convnext.{i}", dilation=dils[i], dw_suffix=".dwconv.net", eps=1e-6, fp16_safe=fp16_safe, causal=True)
            for i in range(10)
        ])

        # Exact algebraic fold of final_norm (BatchNorm1d) into head.layer1 (Conv1d k=3)!
        fw, fb = fold_batchnorm_into_conv1d(
            inits["tts.ae.decoder.final_norm.norm.weight"],
            inits["tts.ae.decoder.final_norm.norm.bias"],
            inits["tts.ae.decoder.final_norm.norm.running_mean"],
            inits["tts.ae.decoder.final_norm.norm.running_var"],
            inits["tts.ae.decoder.head.layer1.net.weight"],
            inits["tts.ae.decoder.head.layer1.net.bias"],
            eps=1e-5,
        )
        self.head1 = make_conv1d_as_2d(fw, fb)
        self.prelu_slope = float(inits["onnx::PRelu_1506"].reshape(-1)[0])
        self.head2 = make_conv1d_as_2d(inits["tts.ae.decoder.head.layer2.weight"], None)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: [1, 144, 1, T_lat] -> wav: [1, T_lat * 3072]
        T = self.lat_len
        # Unpack [1, 24*6, 1, T] -> [1, 24, 6, T] -> [1, 24, T, 6] -> [1, 24, 1, 6*T]
        x = (latent * self.inv_norm_scale).view(1, 24, 6, T).permute(0, 1, 3, 2).reshape(1, 24, 1, T * 6)
        x = x * self.latent_std + self.latent_mean
        x = self.embed_conv(replicate_pad_w_nchw(x, 6, 0))
        for blk in self.convnext:
            x = blk(x, None)
        x = self.head1(replicate_pad_w_nchw(x, 2, 0))
        x = F.leaky_relu(x, negative_slope=self.prelu_slope)
        x = self.head2(x)  # [1, 512, 1, 6*T]
        # Reshape [1, 512, 1, 6*T] -> [1, 6*T*512] (matches ONNX Transpose(0,2,1)->reshape)
        return x.squeeze(2).transpose(1, 2).reshape(1, T * 6 * 512)


# ---------------------------------------------------------------------------
# Submodel 4: VectorEstimator (Base, Hoisted, Unrolled 4/8, FP32-xt, W8!)
# ---------------------------------------------------------------------------

def _ve_weight_map(ve_inits: dict[str, np.ndarray], ve_mm: list[tuple[int, str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: arr.T for _, name, arr in ve_mm}


# Exact stage weight names verified from ONNX node dump
_VE_STAGE_MAP = [
    # (main_block_base, time_w, tq_w, tk_w, tv_w, to_w, sq_w, sk_w, sv_w, so_w)
    (0,  "onnx::MatMul_3384", "onnx::MatMul_3390", "onnx::MatMul_3391", "onnx::MatMul_3392", "onnx::MatMul_3399", "onnx::MatMul_3405", "onnx::MatMul_3406", "onnx::MatMul_3407", "onnx::MatMul_3408"),
    (6,  "onnx::MatMul_3429", "onnx::MatMul_3435", "onnx::MatMul_3436", "onnx::MatMul_3437", "onnx::MatMul_3444", "onnx::MatMul_3450", "onnx::MatMul_3451", "onnx::MatMul_3452", "onnx::MatMul_3453"),
    (12, "onnx::MatMul_3474", "onnx::MatMul_3480", "onnx::MatMul_3481", "onnx::MatMul_3482", "onnx::MatMul_3489", "onnx::MatMul_3495", "onnx::MatMul_3496", "onnx::MatMul_3497", "onnx::MatMul_3498"),
    (18, "onnx::MatMul_3519", "onnx::MatMul_3525", "onnx::MatMul_3526", "onnx::MatMul_3527", "onnx::MatMul_3534", "onnx::MatMul_3540", "onnx::MatMul_3541", "onnx::MatMul_3542", "onnx::MatMul_3543"),
]


class VectorFieldCoreNCHW(nn.Module):
    """Core Supertonic 3 vector field operating on 4D NCHW tensors.
    Supports exact parity mode (`B=2` batch dim) AND hoisted/unrolled ANE mode."""

    def __init__(self, ve_inits: dict[str, np.ndarray], ve_mm: list[tuple[int, str, np.ndarray]], fp16_safe: bool = True, neg_mask_bias: float = -1e4):
        super().__init__()
        self.neg_mask_bias = float(neg_mask_bias)
        mm = _ve_weight_map(ve_inits, ve_mm)
        p_vf = "vector_estimator.tts.ttl.vector_field"

        self.proj_in = make_conv1d_as_2d(ve_inits[f"{p_vf}.proj_in.net.weight"], None)

        # Time encoder buffers & MLP
        self.register_buffer("time_freqs", torch.from_numpy(ve_inits["/vector_estimator/vector_field/time_encoder/sinusoidal/Constant_3_output_0"].astype(np.float32)).view(1, 32))
        self.time_fc0 = make_conv1x1(ve_inits[f"{p_vf}.time_encoder.mlp.0.linear.weight"], ve_inits[f"{p_vf}.time_encoder.mlp.0.linear.bias"])
        self.time_fc1 = make_conv1x1(ve_inits[f"{p_vf}.time_encoder.mlp.2.linear.weight"], ve_inits[f"{p_vf}.time_encoder.mlp.2.linear.bias"])

        # Conditional style key + uncond special tokens (ALL 100% static constants!)
        self.register_buffer("cond_style_k", torch.from_numpy(ve_inits["/vector_estimator/Expand_output_0"].astype(np.float32)).permute(0, 2, 1).unsqueeze(2).contiguous())  # [1, 256, 1, 50]
        self.register_buffer("uncond_text", torch.from_numpy(ve_inits["vector_estimator.tts.ttl.uncond_masker.text_special_token"].astype(np.float32)).view(1, 256, 1, 1))
        self.register_buffer("uncond_style_k", torch.from_numpy(ve_inits["vector_estimator.tts.ttl.uncond_masker.style_key_special_token"].astype(np.float32)).permute(0, 2, 1).unsqueeze(2).contiguous())  # [1, 256, 1, 50]
        self.register_buffer("uncond_style_v", torch.from_numpy(ve_inits["vector_estimator.tts.ttl.uncond_masker.style_value_special_token"].astype(np.float32)).permute(0, 2, 1).unsqueeze(2).contiguous())
        self.register_buffer("rope_theta", torch.from_numpy(ve_inits[f"{p_vf}.main_blocks.3.attn.theta"].astype(np.float32)).view(32))

        self.stages = nn.ModuleList()
        for base, tw, tqw, tkw, tvw, tow, sqw, skw, svw, sow in _VE_STAGE_MAP:
            mb = f"{p_vf}.main_blocks"
            c0 = nn.ModuleList([
                ConvNeXtBlockNCHW(ve_inits, f"{mb}.{base}.convnext.{j}", dilation=d, eps=1e-6, fp16_safe=fp16_safe)
                for j, d in enumerate([1, 2, 4, 8])
            ])
            t_lin = make_conv1x1(mm[tw], ve_inits[f"{mb}.{base+1}.linear.linear.bias"])
            c1 = ConvNeXtBlockNCHW(ve_inits, f"{mb}.{base+2}.convnext.0", dilation=1, eps=1e-6, fp16_safe=fp16_safe)
            t_norm = LayerNormNCHW(ve_inits[f"{mb}.{base+3}.norm.norm.weight"], ve_inits[f"{mb}.{base+3}.norm.norm.bias"], eps=1e-6, fp16_safe=fp16_safe)
            t_wq = make_conv1x1(mm[tqw], ve_inits[f"{mb}.{base+3}.attn.W_query.linear.bias"])
            t_wk = make_conv1x1(mm[tkw], ve_inits[f"{mb}.{base+3}.attn.W_key.linear.bias"])
            t_wv = make_conv1x1(mm[tvw], ve_inits[f"{mb}.{base+3}.attn.W_value.linear.bias"])
            t_wo = make_conv1x1(mm[tow], ve_inits[f"{mb}.{base+3}.attn.out_fc.linear.bias"])
            c2 = ConvNeXtBlockNCHW(ve_inits, f"{mb}.{base+4}.convnext.0", dilation=1, eps=1e-6, fp16_safe=fp16_safe)
            s_norm = LayerNormNCHW(ve_inits[f"{mb}.{base+5}.norm.norm.weight"], ve_inits[f"{mb}.{base+5}.norm.norm.bias"], eps=1e-6, fp16_safe=fp16_safe)
            s_attn = StyleCrossAttn2D(
                mm[sqw], ve_inits[f"{mb}.{base+5}.attention.W_query.linear.bias"],
                mm[skw], ve_inits[f"{mb}.{base+5}.attention.W_key.linear.bias"],
                mm[svw], ve_inits[f"{mb}.{base+5}.attention.W_value.linear.bias"],
                mm[sow], ve_inits[f"{mb}.{base+5}.attention.out_fc.linear.bias"],
                n_heads=2, scale_div=16.0,
            )
            self.stages.append(nn.ModuleDict({
                "c0": c0, "t_lin": t_lin, "c1": c1,
                "t_norm": t_norm, "t_wq": t_wq, "t_wk": t_wk, "t_wv": t_wv, "t_wo": t_wo,
                "c2": c2, "s_norm": s_norm, "s_attn": s_attn,
            }))

        self.last_convnext = nn.ModuleList([
            ConvNeXtBlockNCHW(ve_inits, f"{p_vf}.last_convnext.convnext.{j}", dilation=1, eps=1e-6, fp16_safe=fp16_safe)
            for j in range(4)
        ])
        self.proj_out = make_conv1d_as_2d(ve_inits[f"{p_vf}.proj_out.net.weight"], None)

    def encode_time(self, t_scalar: torch.Tensor) -> torch.Tensor:
        # t_scalar: [1] -> returns [1, 64, 1, 1]
        ang = t_scalar.view(1, 1) * 1000.0 * self.time_freqs  # [1, 32]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).view(1, 64, 1, 1)
        h = self.time_fc0(emb)
        h = h * torch.tanh(F.softplus(h))  # Mish
        return self.time_fc1(h)

    @staticmethod
    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, 8, T, 64], cos/sin: [1, 1, T, 32]
        x1 = x[:, :, :, :32]
        x2 = x[:, :, :, 32:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward_velocity_unhoisted(
        self,
        xt: torch.Tensor,           # [1, 144, 1, L]
        text_emb: torch.Tensor,     # [1, 256, 1, T]
        style_ttl: torch.Tensor,    # [1, 256, 1, 50]
        lmask: torch.Tensor,        # [1, 1, 1, L]
        tmask: torch.Tensor,        # [1, 1, 1, T]
        cos_q: torch.Tensor,        # [1, 1, L, 32]
        sin_q: torch.Tensor,        # [1, 1, L, 32]
        cos_k: torch.Tensor,        # [1, 1, T, 32]
        sin_k: torch.Tensor,        # [1, 1, T, 32]
        t_scalar: torch.Tensor,     # [1]
        lat_len: int | None = None,
        text_len: int | None = None,
    ) -> torch.Tensor:
        L = int(lat_len if lat_len is not None else xt.shape[3])
        T = int(text_len if text_len is not None else text_emb.shape[3])
        t_emb = self.encode_time(t_scalar)
        # Build B=2 CFG batch (cond, uncond)
        x = torch.cat([xt, xt], dim=0)
        lm = torch.cat([lmask, lmask], dim=0)
        l_last, l_inv = compute_valid_edge_masks(lmask, L)
        lm_last = torch.cat([l_last, l_last], dim=0)
        lm_inv = torch.cat([l_inv, l_inv], dim=0)
        uncond_te = self.uncond_text.repeat(1, 1, 1, T)
        te_2 = torch.cat([text_emb, uncond_te], dim=0)
        sk_2 = torch.cat([self.cond_style_k, self.uncond_style_k], dim=0)
        sv_2 = torch.cat([style_ttl, self.uncond_style_v], dim=0)
        k_bias = (1.0 - tmask) * self.neg_mask_bias  # [1, 1, 1, T]

        h = self.proj_in(x) * lm
        for st in self.stages:
            for blk in st["c0"]:
                h = blk(h, lm, lm_last, lm_inv)
            h = (h + st["t_lin"](t_emb)) * lm
            h = st["c1"](h, lm, lm_last, lm_inv)

            # RoPE text cross-attention (scale_div = 16.0!)
            q = self.apply_rope(st["t_wq"](h).view(2, 8, 64, L).transpose(2, 3), cos_q, sin_q) * (1.0 / 16.0)
            k = self.apply_rope(st["t_wk"](te_2).view(2, 8, 64, T).transpose(2, 3), cos_k, sin_k).transpose(2, 3)
            v = st["t_wv"](te_2).view(2, 8, 64, T).transpose(2, 3)
            scores = torch.matmul(q, k) + k_bias
            p = F.softmax(scores, dim=-1) * lm.view(2, 1, L, 1)
            attn_out = torch.matmul(p, v).transpose(2, 3).contiguous().view(2, 512, 1, L)
            h = st["t_norm"](h + st["t_wo"](attn_out) * lm) * lm

            h = st["c2"](h, lm, lm_last, lm_inv)

            # Style cross-attention
            h = st["s_norm"](h + st["s_attn"](h, sk_2, sv_2, lm, batch_size=2, seq_len=L)) * lm

        for blk in self.last_convnext:
            h = blk(h, lm, lm_last, lm_inv)
        out = self.proj_out(h) * lm  # [2, 144, 1, L]
        v_cond = out[0:1]
        v_uncond = out[1:2]
        return CFG_COND_SCALE * v_cond - CFG_UNCOND_SCALE * v_uncond

    def precompute_hoisted_cond(
        self,
        text_emb: torch.Tensor,    # [1, 256, 1, T]
        style_ttl: torch.Tensor,   # [1, 256, 1, 50]
        cos_k: torch.Tensor,       # [1, 1, T, 32]
        sin_k: torch.Tensor,       # [1, 1, T, 32]
        text_len: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """One-shot hoisted projections of text_emb (RoPE applied!) and style_ttl (tanh/scale applied!).
        Returns 4 packed tensors:
          - text_k_all: [4, 8, 64, T]
          - text_v_all: [4, 8, T, 64]
          - style_k_all: [4, 2, 128, 50]
          - style_v_all: [4, 2, 50, 128]"""
        T = int(text_len if text_len is not None else text_emb.shape[3])
        tks, tvs, sks, svs = [], [], [], []
        for st in self.stages:
            tk = self.apply_rope(st["t_wk"](text_emb).view(1, 8, 64, T).transpose(2, 3), cos_k, sin_k).transpose(2, 3)
            tv = st["t_wv"](text_emb).view(1, 8, 64, T).transpose(2, 3)
            sk, sv = st["s_attn"].precompute_kv(self.cond_style_k, style_ttl, batch_size=1, style_len=50)
            tks.append(tk)
            tvs.append(tv)
            sks.append(sk)
            svs.append(sv)
        return (
            torch.cat(tks, dim=0),  # [4, 8, 64, T]
            torch.cat(tvs, dim=0),  # [4, 8, T, 64]
            torch.cat(sks, dim=0),  # [4, 2, 128, 50]
            torch.cat(svs, dim=0),  # [4, 2, 50, 128]
        )

    def precompute_uncond_constants(self, T: int, valid_len_mode: str = "mean") -> dict[str, torch.Tensor]:
        """Exact unconditional text/style K/V!
        Note: unconditional text_emb repeats `uncond_text` across T, and RoPE uses `cos_k, sin_k`!
        WAIT: `uncond_text` K projection is constant across T, only RoPE multiplies it by cos_k/sin_k —
        so we bake the raw `uncond_text_k_raw [4, 8, 1, 64]` (constant!) and rotate by `cos_k/sin_k`,
        while `uncond_text_v` and `uncond_style_k/v` are 100% STATIC CONSTANTS (zero cos/sin needed)!"""
        uk_raw_list, uv_list, usk_list, usv_list = [], [], [], []
        with torch.no_grad():
            for st in self.stages:
                # [1, 8, 1, 64]
                uk = st["t_wk"](self.uncond_text).view(1, 8, 1, 64)
                uv = st["t_wv"](self.uncond_text).view(1, 8, 1, 64)
                usk, usv = st["s_attn"].precompute_kv(self.uncond_style_k, self.uncond_style_v)
                uk_raw_list.append(uk)
                uv_list.append(uv)
                usk_list.append(usk)
                usv_list.append(usv)
        return {
            "uk_raw": torch.cat(uk_raw_list, dim=0),  # [4, 8, 1, 64]
            "uv": torch.cat(uv_list, dim=0),          # [4, 8, 1, 64]
            "usk": torch.cat(usk_list, dim=0),        # [4, 2, 128, 50]
            "usv": torch.cat(usv_list, dim=0),        # [4, 2, 50, 128]
        }

    def forward_velocity_hoisted(
        self,
        xt: torch.Tensor,          # [1, 144, 1, L]
        text_k_all: torch.Tensor,  # [4, 8, 64, T]
        text_v_all: torch.Tensor,  # [4, 8, T, 64]
        style_k_all: torch.Tensor, # [4, 2, 128, 50]
        style_v_all: torch.Tensor, # [4, 2, 50, 128]
        uncond_uk_raw: torch.Tensor, # [4, 8, 1, 64]
        uncond_uv: torch.Tensor,     # [4, 8, 1, 64]
        uncond_usk: torch.Tensor,    # [4, 2, 128, 50]
        uncond_usv: torch.Tensor,    # [4, 2, 50, 128]
        lmask: torch.Tensor,         # [1, 1, 1, L]
        k_bias: torch.Tensor,        # [1, 1, 1, T]
        cos_q: torch.Tensor,         # [1, 1, L, 32]
        sin_q: torch.Tensor,         # [1, 1, L, 32]
        cos_k: torch.Tensor,         # [1, 1, T, 32]
        sin_k: torch.Tensor,         # [1, 1, T, 32]
        time_cond_biases: list[torch.Tensor], # 4 x [1, 512, 1, 1]
        lat_len: int | None = None,
        text_len: int | None = None,
        lm_last: torch.Tensor | None = None,
        lm_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L = int(lat_len if lat_len is not None else xt.shape[3])
        T = int(text_len if text_len is not None else text_k_all.shape[3])
        # Pack cond (batch 0) and uncond (batch 1) cleanly on batch dim=2 (already 4D!)
        # Actually batch=2 shares ALL Conv2d weights cleanly on ANE.
        x = torch.cat([xt, xt], dim=0)
        lm = torch.cat([lmask, lmask], dim=0)
        if lm_last is None or lm_inv is None:
            l_last, l_inv = compute_valid_edge_masks(lmask, L)
            lm_last = torch.cat([l_last, l_last], dim=0)
            lm_inv = torch.cat([l_inv, l_inv], dim=0)
        h = self.proj_in(x) * lm
        lm_q = lm.view(2, 1, L, 1)

        for i, st in enumerate(self.stages):
            for blk in st["c0"]:
                h = blk(h, lm, lm_last, lm_inv)
            h = (h + time_cond_biases[i]) * lm
            h = st["c1"](h, lm, lm_last, lm_inv)

            # Text cross-attn using hoisted cond K/V + rotated constant uncond K/V
            q = self.apply_rope(st["t_wq"](h).view(2, 8, 64, L).transpose(2, 3), cos_q, sin_q) * (1.0 / 16.0)
            uk_rot = self.apply_rope(uncond_uk_raw[i : i + 1].expand(1, 8, T, 64), cos_k, sin_k).transpose(2, 3)  # [1, 8, 64, T]
            k_2 = torch.cat([text_k_all[i : i + 1], uk_rot], dim=0)
            v_2 = torch.cat([text_v_all[i : i + 1], uncond_uv[i : i + 1].expand(1, 8, T, 64)], dim=0)
            scores = torch.matmul(q, k_2) + k_bias
            p = F.softmax(scores, dim=-1) * lm_q
            attn_out = torch.matmul(p, v_2).transpose(2, 3).contiguous().view(2, 512, 1, L)
            h = st["t_norm"](h + st["t_wo"](attn_out) * lm) * lm

            h = st["c2"](h, lm, lm_last, lm_inv)

            # Style cross-attn using hoisted cond K/V + constant uncond K/V
            sk_2 = torch.cat([style_k_all[i : i + 1], uncond_usk[i : i + 1]], dim=0)
            sv_2 = torch.cat([style_v_all[i : i + 1], uncond_usv[i : i + 1]], dim=0)
            h = st["s_norm"](h + st["s_attn"].forward_with_kv(h, sk_2, sv_2, lm, batch_size=2, seq_len=L)) * lm

        for blk in self.last_convnext:
            h = blk(h, lm, lm_last, lm_inv)
        out = self.proj_out(h) * lm
        return CFG_COND_SCALE * out[0:1] - CFG_UNCOND_SCALE * out[1:2]


# ---------------------------------------------------------------------------
# Traceable CoreML wrapper modules
# ---------------------------------------------------------------------------

class VEBaseWrapper(nn.Module):
    def __init__(self, core: VectorFieldCoreNCHW, text_len: int, lat_len: int):
        super().__init__()
        self.core = core
        self.text_len = text_len
        self.lat_len = lat_len

    def forward(self, noisy_latent, text_emb, style_ttl, latent_mask, text_mask, cos_q, sin_q, cos_k, sin_k, current_step):
        t = current_step / 8.0
        v_cfg = self.core.forward_velocity_unhoisted(
            noisy_latent, text_emb, style_ttl, latent_mask, text_mask, cos_q, sin_q, cos_k, sin_k, t,
            lat_len=self.lat_len, text_len=self.text_len,
        )
        return (noisy_latent + 0.125 * v_cfg) * latent_mask


class CondPrecomputeWrapper(nn.Module):
    def __init__(self, core: VectorFieldCoreNCHW, text_len: int):
        super().__init__()
        self.core = core
        self.text_len = text_len

    def forward(self, text_emb, style_ttl, cos_k, sin_k):
        return self.core.precompute_hoisted_cond(text_emb, style_ttl, cos_k, sin_k, text_len=self.text_len)


class VEHoistedStepWrapper(nn.Module):
    """Single-step hoisted VectorEstimator (Path B+1 / B+3a).
    Precomputes time_cond_bias inside or accepts t_scalar."""

    def __init__(self, core: VectorFieldCoreNCHW, T: int, L: int):
        super().__init__()
        self.core = core
        self.text_len = T
        self.lat_len = L
        consts = core.precompute_uncond_constants(T)
        self.register_buffer("uncond_uk_raw", consts["uk_raw"])
        self.register_buffer("uncond_uv", consts["uv"])
        self.register_buffer("uncond_usk", consts["usk"])
        self.register_buffer("uncond_usv", consts["usv"])

    def forward(self, noisy_latent, text_k_all, text_v_all, style_k_all, style_v_all, latent_mask, k_bias, cos_q, sin_q, cos_k, sin_k, t_scalar):
        t_emb = self.core.encode_time(t_scalar)
        t_biases = [st["t_lin"](t_emb) for st in self.core.stages]
        v_cfg = self.core.forward_velocity_hoisted(
            noisy_latent, text_k_all, text_v_all, style_k_all, style_v_all,
            self.uncond_uk_raw, self.uncond_uv, self.uncond_usk, self.uncond_usv,
            latent_mask, k_bias, cos_q, sin_q, cos_k, sin_k, t_biases,
            lat_len=self.lat_len, text_len=self.text_len,
        )
        return (noisy_latent + 0.125 * v_cfg) * latent_mask


class VEHoistedUnrolledWrapper(nn.Module):
    """In-graph unrolled Euler ODE VectorEstimator (Path B+2 / B+3b).
    All weights are shared across unrolled steps; `time_cond_biases` for each step
    are baked as tiny constant tensors (zero time_encoder at runtime!)."""

    def __init__(self, core: VectorFieldCoreNCHW, T: int, L: int, step_indices: list[int], total_steps: int = 8, xt_fp32_accum: bool = False):
        super().__init__()
        self.core = core
        self.text_len = T
        self.lat_len = L
        self.total_steps = total_steps
        self.dt = 1.0 / float(total_steps)
        self.xt_fp32_accum = xt_fp32_accum
        self.num_steps = len(step_indices)
        consts = core.precompute_uncond_constants(T)
        self.register_buffer("uncond_uk_raw", consts["uk_raw"])
        self.register_buffer("uncond_uv", consts["uv"])
        self.register_buffer("uncond_usk", consts["usk"])
        self.register_buffer("uncond_usv", consts["usv"])
        with torch.no_grad():
            for s_i, step in enumerate(step_indices):
                t_val = torch.tensor([float(step) / float(total_steps)], dtype=torch.float32)
                t_emb = core.encode_time(t_val)
                for l_i, st in enumerate(core.stages):
                    self.register_buffer(f"tb_{s_i}_{l_i}", st["t_lin"](t_emb).detach().contiguous())

    def forward(self, noisy_latent, text_k_all, text_v_all, style_k_all, style_v_all, latent_mask, k_bias, cos_q, sin_q, cos_k, sin_k):
        xt = noisy_latent
        l_last, l_inv = compute_valid_edge_masks(latent_mask, self.lat_len)
        lm_last = torch.cat([l_last, l_last], dim=0)
        lm_inv = torch.cat([l_inv, l_inv], dim=0)
        for s_i in range(self.num_steps):
            t_biases = [getattr(self, f"tb_{s_i}_{l_i}") for l_i in range(4)]
            v_cfg = self.core.forward_velocity_hoisted(
                xt, text_k_all, text_v_all, style_k_all, style_v_all,
                self.uncond_uk_raw, self.uncond_uv, self.uncond_usk, self.uncond_usv,
                latent_mask, k_bias, cos_q, sin_q, cos_k, sin_k, t_biases,
                lat_len=self.lat_len, text_len=self.text_len,
                lm_last=lm_last, lm_inv=lm_inv,
            )
            if self.xt_fp32_accum:
                xt = ((xt.float() + self.dt * v_cfg.float()) * latent_mask.float()).to(xt.dtype)
            else:
                xt = (xt + self.dt * v_cfg) * latent_mask
        return xt


# ---------------------------------------------------------------------------
# Pre-export PyTorch <-> ONNX FP32 parity gate
# ---------------------------------------------------------------------------

def run_parity_gate(onnx_dir: pathlib.Path, gold_dir: pathlib.Path) -> tuple[dict, dict, dict, dict, np.ndarray]:
    print("=== Running Pre-Export PyTorch <-> ONNX FP32 Parity Gate ===", flush=True)
    dp_inits = load_onnx_inits(onnx_dir / "duration_predictor.onnx")
    te_inits = load_onnx_inits(onnx_dir / "text_encoder.onnx")
    te_mm = load_onnx_matmul_map(onnx_dir / "text_encoder.onnx")
    ve_inits = load_onnx_inits(onnx_dir / "vector_estimator.onnx")
    ve_mm = load_onnx_matmul_map(onnx_dir / "vector_estimator.onnx")
    vo_inits = load_onnx_inits(onnx_dir / "vocoder.onnx")

    ref = np.load(gold_dir / "en_short.npz")
    tids = ref["text_ids"][0]
    T = int(tids.shape[0])
    L = int(ref["z0"].shape[2])
    tmask = torch.from_numpy(ref["text_mask"]).unsqueeze(2)  # [1, 1, 1, T]
    lmask = torch.from_numpy(ref["latent_mask"]).unsqueeze(2)  # [1, 1, 1, L]

    # 1. DurationPredictor
    dp = DurationPredictorNCHW(dp_inits, seq_len=T, fp16_safe=False).eval()
    dp_emb_tbl = dp_inits["tts.dp.sentence_encoder.text_embedder.char_embedder.weight"]
    dp_char = torch.from_numpy(dp_emb_tbl[tids].T).view(1, 64, 1, T)
    sdp_flat = torch.from_numpy(ref["style_dp"].reshape(1, 128, 1, 1))
    bias_dp = torch.zeros(1, 1, T + 1, T + 1)
    with torch.no_grad():
        got_dur = dp(dp_char, sdp_flat, tmask, bias_dp).numpy()
    err_dp = float(np.max(np.abs(got_dur - ref["duration"])))
    print(f"  [1/4] DurationPredictor: ref={ref['duration'][0]:.6f} got={got_dur[0]:.6f} max|d|={err_dp:.2e}", flush=True)

    # 2. TextEncoder
    te = TextEncoderNCHW(te_inits, te_mm, seq_len=T, fp16_safe=False).eval()
    te_emb_tbl = te_inits["tts.ttl.text_encoder.text_embedder.char_embedder.weight"]
    te_char = torch.from_numpy(te_emb_tbl[tids].T).view(1, 256, 1, T)
    sttl = torch.from_numpy(ref["style_ttl"]).permute(0, 2, 1).unsqueeze(2).contiguous()  # [1, 256, 1, 50]
    bias_te = torch.zeros(1, 1, T, T)
    with torch.no_grad():
        got_te = te(te_char, sttl, tmask, bias_te).squeeze(2).numpy()
    err_te = float(np.max(np.abs(got_te - ref["text_emb"])))
    print(f"  [2/4] TextEncoder      : max|d|={err_te:.2e}", flush=True)

    # 3. VectorEstimator (step 0 + hoisted parity check)
    core = VectorFieldCoreNCHW(ve_inits, ve_mm, fp16_safe=False, neg_mask_bias=-1e9).eval()
    theta = ve_inits["vector_estimator.tts.ttl.vector_field.main_blocks.3.attn.theta"]
    cos_q_np, sin_q_np = compute_supertonic_rope(L, L, theta)
    cos_k_np, sin_k_np = compute_supertonic_rope(T, T, theta)
    cos_q, sin_q = torch.from_numpy(cos_q_np), torch.from_numpy(sin_q_np)
    cos_k, sin_k = torch.from_numpy(cos_k_np), torch.from_numpy(sin_k_np)
    z0_t = torch.from_numpy(ref["z0"]).unsqueeze(2)
    te_t = torch.from_numpy(ref["text_emb"]).unsqueeze(2)
    k_bias = (1.0 - tmask) * (-1e9)
    with torch.no_grad():
        v0 = core.forward_velocity_unhoisted(z0_t, te_t, sttl, lmask, tmask, cos_q, sin_q, cos_k, sin_k, torch.tensor([0.0]))
        got_x1 = ((z0_t + 0.125 * v0) * lmask).squeeze(2).numpy()
        # Hoisted parity
        tk, tv, sk, sv = core.precompute_hoisted_cond(te_t, sttl, cos_k, sin_k)
        uc = core.precompute_uncond_constants(T)
        tb = [st["t_lin"](core.encode_time(torch.tensor([0.0]))) for st in core.stages]
        vh = core.forward_velocity_hoisted(z0_t, tk, tv, sk, sv, uc["uk_raw"], uc["uv"], uc["usk"], uc["usv"], lmask, k_bias, cos_q, sin_q, cos_k, sin_k, tb)
        got_x1_h = ((z0_t + 0.125 * vh) * lmask).squeeze(2).numpy()
    err_ve = float(np.max(np.abs(got_x1 - ref["step_outs"][0])))
    err_hoist = float(np.max(np.abs(got_x1 - got_x1_h)))
    print(f"  [3/4] VectorEstimator  : max|d|={err_ve:.2e}  hoisted_vs_unhoisted max|d|={err_hoist:.2e}", flush=True)

    # 4. Vocoder
    vo = VocoderNCHW(vo_inits, lat_len=L, fp16_safe=False).eval()
    with torch.no_grad():
        got_wav = vo(torch.from_numpy(ref["xt_final"]).unsqueeze(2)).numpy()
    err_vo = float(np.max(np.abs(got_wav - ref["wav"])))
    print(f"  [4/4] Vocoder          : max|d|={err_vo:.2e}", flush=True)

    # Static-bucket padded (64x64) vs UNPADDED ONNX gold (T=42, L=34):
    # With valid-edge replicate fill inside non-causal masked ConvNeXt blocks,
    # padded static buckets must match unpadded ONNX FP32 to <1e-4 across DP, TE, and 8-step VE.
    T_b, L_b = 64, 64
    tids_p = np.zeros(T_b, dtype=np.int64); tids_p[:T] = tids
    tmask_p4 = torch.zeros(1, 1, 1, T_b); tmask_p4[:, :, :, :T] = 1.0
    dp_m_p = torch.cat([torch.ones(1, 1, 1, 1), tmask_p4], dim=3)
    bias_dp_p = torch.where(dp_m_p > 0.5, 0.0, -1e9).expand(1, 1, T_b + 1, T_b + 1).contiguous()
    dp_p = DurationPredictorNCHW(dp_inits, seq_len=T_b, fp16_safe=False).eval()
    with torch.no_grad():
        got_dur_p = dp_p(torch.from_numpy(dp_emb_tbl[tids_p].T).view(1, 64, 1, T_b), sdp_flat, tmask_p4, bias_dp_p).numpy()
    err_dp_pad = float(np.max(np.abs(got_dur_p - ref["duration"])))

    bias_te_p = torch.where(tmask_p4 > 0.5, 0.0, -1e9).expand(1, 1, T_b, T_b).contiguous()
    te_p = TextEncoderNCHW(te_inits, te_mm, seq_len=T_b, fp16_safe=False).eval()
    with torch.no_grad():
        got_te_p_full = te_p(torch.from_numpy(te_emb_tbl[tids_p].T).view(1, 256, 1, T_b), sttl, tmask_p4, bias_te_p)
    err_te_pad = float(np.max(np.abs(got_te_p_full.squeeze(2).numpy()[:, :, :T] - ref["text_emb"])))

    lmask_p4 = torch.zeros(1, 1, 1, L_b); lmask_p4[:, :, :, :L] = 1.0
    z0_p = torch.zeros(1, 144, 1, L_b); z0_p[:, :, 0, :L] = torch.from_numpy(ref["z0"])
    cos_qp, sin_qp = [torch.from_numpy(x) for x in compute_supertonic_rope(L, L_b, theta)]
    cos_kp, sin_kp = [torch.from_numpy(x) for x in compute_supertonic_rope(T, T_b, theta)]
    with torch.no_grad():
        xt_p = z0_p.clone()
        for s in range(8):
            v_p = core.forward_velocity_unhoisted(
                xt_p, got_te_p_full, sttl, lmask_p4, tmask_p4,
                cos_qp, sin_qp, cos_kp, sin_kp, torch.tensor([float(s) / 8.0]),
                lat_len=L_b, text_len=T_b,
            )
            xt_p = (xt_p + 0.125 * v_p) * lmask_p4
    err_ve_pad = float(np.max(np.abs(xt_p[:, :, 0, :L].numpy() - ref["xt_final"])))
    print(f"  [PAD] DP T={T}->64     : max|d|={err_dp_pad:.2e} (vs unpadded ONNX)", flush=True)
    print(f"  [PAD] TE T={T}->64     : max|d|={err_te_pad:.2e} (vs unpadded ONNX)", flush=True)
    print(f"  [PAD] VE8 ({T},{L})->64: max|d|={err_ve_pad:.2e} (vs unpadded ONNX)", flush=True)

    assert err_dp < 1e-4, f"DP parity failed: {err_dp}"
    assert err_te < 1e-4, f"TE parity failed: {err_te}"
    assert err_ve < 1e-4, f"VE parity failed: {err_ve}"
    assert err_hoist < 1e-5, f"Hoist parity failed: {err_hoist}"
    assert err_vo < 1e-4, f"VO parity failed: {err_vo}"
    assert err_dp_pad < 1e-4, f"DP padded-vs-unpadded parity failed: {err_dp_pad}"
    assert err_te_pad < 1e-4, f"TE padded-vs-unpadded parity failed: {err_te_pad}"
    assert err_ve_pad < 1e-4, f"VE 8-step padded-vs-unpadded parity failed: {err_ve_pad}"
    print("=== PARITY GATE PASSED (<1e-4 on all 4 submodels + hoist + padded-vs-unpadded!) ===", flush=True)
    return dp_inits, te_inits, ve_inits, vo_inits, theta


# ---------------------------------------------------------------------------
# CoreML Multi-Function compilation helpers
# ---------------------------------------------------------------------------

def _trace_module(mod: nn.Module, ex: tuple[torch.Tensor, ...]) -> Any:
    """Compat helper: torch.jit.trace moved to torch.jit._trace.trace in PyTorch 2.16."""
    trace_fn = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    return trace_fn(mod, ex)


def _quantize_w8(mlmodel: Any, enabled: bool) -> Any:
    if not enabled:
        return mlmodel
    import coremltools as ct
    cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=256
        )
    )
    return ct.optimize.coreml.linear_quantize_weights(mlmodel, config=cfg)


def _save_and_compile_multifunction(
    pkg_map: dict[str, str],
    default_fn: str,
    model_name: str,
    out_dir: pathlib.Path,
) -> pathlib.Path:
    import coremltools as ct

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(pkg_map) == 1:
        only_pkg = pathlib.Path(next(iter(pkg_map.values())))
        merged = out_dir / f"{model_name}.mlpackage"
        if merged.exists():
            shutil.rmtree(merged)
        shutil.move(str(only_pkg), str(merged))
    else:
        desc = ct.utils.MultiFunctionDescriptor()
        for fn_name, p in pkg_map.items():
            desc.add_function(p, src_function_name="main", target_function_name=fn_name)
        desc.default_function_name = default_fn
        merged = out_dir / f"{model_name}.mlpackage"
        if merged.exists():
            shutil.rmtree(merged)
        ct.utils.save_multifunction(desc, str(merged))
        for p in pkg_map.values():
            if pathlib.Path(p).exists():
                shutil.rmtree(p)

    dst_mlc = out_dir / f"{model_name}.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(merged), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(merged)
    return dst_mlc


def build_duration_predictor(dp_inits: dict[str, np.ndarray], out_dir: pathlib.Path) -> None:
    import coremltools as ct
    t0 = time.perf_counter()
    pkgs = {}
    for tb in TEXT_BUCKETS:
        mod = DurationPredictorNCHW(dp_inits, seq_len=tb, fp16_safe=True).eval()
        ex = (torch.zeros(1, 64, 1, tb), torch.zeros(1, 128, 1, 1), torch.ones(1, 1, 1, tb), torch.zeros(1, 1, tb + 1, tb + 1))
        with torch.no_grad():
            tr = _trace_module(mod, ex)
        m = ct.convert(
            tr,
            inputs=[
                ct.TensorType("char_embeds", (1, 64, 1, tb), dtype=np.float16),
                ct.TensorType("style_dp_flat", (1, 128, 1, 1), dtype=np.float16),
                ct.TensorType("text_mask", (1, 1, 1, tb), dtype=np.float16),
                ct.TensorType("attn_bias", (1, 1, tb + 1, tb + 1), dtype=np.float16),
            ],
            outputs=[ct.TensorType("duration", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        p = out_dir / f"tmp_dp_{tb}.mlpackage"
        if p.exists(): shutil.rmtree(p)
        m.save(str(p))
        pkgs[f"t{tb}"] = str(p)
    _save_and_compile_multifunction(pkgs, "t128", "DurationPredictor_v2", out_dir)
    # Save embedding table FP16 for zero-CPU-gather host lookup
    dp_inits["tts.dp.sentence_encoder.text_embedder.char_embedder.weight"].astype(np.float16).tofile(out_dir / "dp_char_embed.bin")
    print(f"Built DurationPredictor_v2.mlmodelc in {time.perf_counter()-t0:.1f}s", flush=True)


def build_text_encoder(te_inits: dict[str, np.ndarray], te_mm: list, out_dir: pathlib.Path) -> None:
    import coremltools as ct
    t0 = time.perf_counter()
    pkgs = {}
    for tb in TEXT_BUCKETS:
        mod = TextEncoderNCHW(te_inits, te_mm, seq_len=tb, fp16_safe=True).eval()
        ex = (torch.zeros(1, 256, 1, tb), torch.zeros(1, 256, 1, 50), torch.ones(1, 1, 1, tb), torch.zeros(1, 1, tb, tb))
        with torch.no_grad():
            tr = _trace_module(mod, ex)
        m = ct.convert(
            tr,
            inputs=[
                ct.TensorType("char_embeds", (1, 256, 1, tb), dtype=np.float16),
                ct.TensorType("style_ttl", (1, 256, 1, 50), dtype=np.float16),
                ct.TensorType("text_mask", (1, 1, 1, tb), dtype=np.float16),
                ct.TensorType("attn_bias", (1, 1, tb, tb), dtype=np.float16),
            ],
            outputs=[ct.TensorType("text_emb", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        p = out_dir / f"tmp_te_{tb}.mlpackage"
        if p.exists(): shutil.rmtree(p)
        m.save(str(p))
        pkgs[f"t{tb}"] = str(p)
    _save_and_compile_multifunction(pkgs, "t128", "TextEncoder_v2", out_dir)
    te_inits["tts.ttl.text_encoder.text_embedder.char_embedder.weight"].astype(np.float16).tofile(out_dir / "te_char_embed.bin")
    print(f"Built TextEncoder_v2.mlmodelc in {time.perf_counter()-t0:.1f}s", flush=True)


def build_vocoder(vo_inits: dict[str, np.ndarray], out_dir: pathlib.Path, quantize_w8: bool = False) -> None:
    import coremltools as ct
    t0 = time.perf_counter()
    model_name = "Vocoder_v2_w8" if quantize_w8 else "Vocoder_v2"
    pkgs = {}
    for lb in LAT_BUCKETS:
        mod = VocoderNCHW(vo_inits, lat_len=lb, fp16_safe=True).eval()
        ex = (torch.zeros(1, 144, 1, lb),)
        with torch.no_grad():
            tr = _trace_module(mod, ex)
        m = ct.convert(
            tr,
            inputs=[ct.TensorType("latent", (1, 144, 1, lb), dtype=np.float16)],
            outputs=[ct.TensorType("wav", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        m = _quantize_w8(m, quantize_w8)
        p = out_dir / f"tmp_{model_name}_{lb}.mlpackage"
        if p.exists(): shutil.rmtree(p)
        m.save(str(p))
        pkgs[f"l{lb}"] = str(p)
    _save_and_compile_multifunction(pkgs, "l128", model_name, out_dir)
    print(f"Built {model_name}.mlmodelc in {time.perf_counter()-t0:.1f}s", flush=True)


def build_cond_precompute(ve_inits: dict[str, np.ndarray], ve_mm: list, out_dir: pathlib.Path) -> None:
    import coremltools as ct
    t0 = time.perf_counter()
    core = VectorFieldCoreNCHW(ve_inits, ve_mm, fp16_safe=True).eval()
    pkgs = {}
    for tb in TEXT_BUCKETS:
        mod = CondPrecomputeWrapper(core, text_len=tb).eval()
        ex = (torch.zeros(1, 256, 1, tb), torch.zeros(1, 256, 1, 50), torch.ones(1, 1, tb, 32), torch.zeros(1, 1, tb, 32))
        with torch.no_grad():
            tr = _trace_module(mod, ex)
        m = ct.convert(
            tr,
            inputs=[
                ct.TensorType("text_emb", (1, 256, 1, tb), dtype=np.float16),
                ct.TensorType("style_ttl", (1, 256, 1, 50), dtype=np.float16),
                ct.TensorType("cos_k", (1, 1, tb, 32), dtype=np.float16),
                ct.TensorType("sin_k", (1, 1, tb, 32), dtype=np.float16),
            ],
            outputs=[
                ct.TensorType("text_k_all", dtype=np.float16),
                ct.TensorType("text_v_all", dtype=np.float16),
                ct.TensorType("style_k_all", dtype=np.float16),
                ct.TensorType("style_v_all", dtype=np.float16),
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        p = out_dir / f"tmp_cond_{tb}.mlpackage"
        if p.exists(): shutil.rmtree(p)
        m.save(str(p))
        pkgs[f"t{tb}"] = str(p)
    _save_and_compile_multifunction(pkgs, "t128", "CondPrecompute_v2", out_dir)
    print(f"Built CondPrecompute_v2.mlmodelc in {time.perf_counter()-t0:.1f}s", flush=True)


def build_ve_variant(
    variant: str,
    ve_inits: dict[str, np.ndarray],
    ve_mm: list,
    out_dir: pathlib.Path,
) -> None:
    import coremltools as ct
    t0 = time.perf_counter()
    core = VectorFieldCoreNCHW(ve_inits, ve_mm, fp16_safe=True, neg_mask_bias=-1e4).eval()
    pkgs = {}
    quantize_w8 = variant.endswith("_w8")
    io_dtype = np.float16

    for fn_name, tb, lb in VE_BUCKETS:
        print(f"  Tracing & converting {variant}/{fn_name} (T={tb}, L={lb}, w8={quantize_w8})...", flush=True)
        if variant == "ve_base_fp16":
            mod = VEBaseWrapper(core, text_len=tb, lat_len=lb).eval()
            ex = (
                torch.zeros(1, 144, 1, lb), torch.zeros(1, 256, 1, tb), torch.zeros(1, 256, 1, 50),
                torch.ones(1, 1, 1, lb), torch.ones(1, 1, 1, tb),
                torch.ones(1, 1, lb, 32), torch.zeros(1, 1, lb, 32),
                torch.ones(1, 1, tb, 32), torch.zeros(1, 1, tb, 32),
                torch.zeros(1),
            )
            inputs = [
                ct.TensorType("noisy_latent", (1, 144, 1, lb), dtype=io_dtype),
                ct.TensorType("text_emb", (1, 256, 1, tb), dtype=io_dtype),
                ct.TensorType("style_ttl", (1, 256, 1, 50), dtype=io_dtype),
                ct.TensorType("latent_mask", (1, 1, 1, lb), dtype=io_dtype),
                ct.TensorType("text_mask", (1, 1, 1, tb), dtype=io_dtype),
                ct.TensorType("cos_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("sin_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("cos_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("sin_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("current_step", (1,), dtype=io_dtype),
            ]
        elif variant in ("ve_hoist_fp16", "ve_hoist_w8"):
            mod = VEHoistedStepWrapper(core, T=tb, L=lb).eval()
            ex = (
                torch.zeros(1, 144, 1, lb),
                torch.zeros(4, 8, 64, tb), torch.zeros(4, 8, tb, 64),
                torch.zeros(4, 2, 128, 50), torch.zeros(4, 2, 50, 128),
                torch.ones(1, 1, 1, lb), torch.zeros(1, 1, 1, tb),
                torch.ones(1, 1, lb, 32), torch.zeros(1, 1, lb, 32),
                torch.ones(1, 1, tb, 32), torch.zeros(1, 1, tb, 32),
                torch.zeros(1),
            )
            inputs = [
                ct.TensorType("noisy_latent", (1, 144, 1, lb), dtype=io_dtype),
                ct.TensorType("text_k_all", (4, 8, 64, tb), dtype=io_dtype),
                ct.TensorType("text_v_all", (4, 8, tb, 64), dtype=io_dtype),
                ct.TensorType("style_k_all", (4, 2, 128, 50), dtype=io_dtype),
                ct.TensorType("style_v_all", (4, 2, 50, 128), dtype=io_dtype),
                ct.TensorType("latent_mask", (1, 1, 1, lb), dtype=io_dtype),
                ct.TensorType("k_bias", (1, 1, 1, tb), dtype=io_dtype),
                ct.TensorType("cos_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("sin_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("cos_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("sin_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("t_scalar", (1,), dtype=io_dtype),
            ]
        elif variant in ("ve_unroll4_fp16", "ve_unroll8_fp16", "ve_unroll8_w8"):
            steps = list(range(4)) if "unroll4" in variant else list(range(8))
            mod = VEHoistedUnrolledWrapper(core, T=tb, L=lb, step_indices=steps, total_steps=8, xt_fp32_accum=True).eval()
            ex = (
                torch.zeros(1, 144, 1, lb),
                torch.zeros(4, 8, 64, tb), torch.zeros(4, 8, tb, 64),
                torch.zeros(4, 2, 128, 50), torch.zeros(4, 2, 50, 128),
                torch.ones(1, 1, 1, lb), torch.zeros(1, 1, 1, tb),
                torch.ones(1, 1, lb, 32), torch.zeros(1, 1, lb, 32),
                torch.ones(1, 1, tb, 32), torch.zeros(1, 1, tb, 32),
            )
            inputs = [
                ct.TensorType("noisy_latent", (1, 144, 1, lb), dtype=io_dtype),
                ct.TensorType("text_k_all", (4, 8, 64, tb), dtype=io_dtype),
                ct.TensorType("text_v_all", (4, 8, tb, 64), dtype=io_dtype),
                ct.TensorType("style_k_all", (4, 2, 128, 50), dtype=io_dtype),
                ct.TensorType("style_v_all", (4, 2, 50, 128), dtype=io_dtype),
                ct.TensorType("latent_mask", (1, 1, 1, lb), dtype=io_dtype),
                ct.TensorType("k_bias", (1, 1, 1, tb), dtype=io_dtype),
                ct.TensorType("cos_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("sin_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("cos_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("sin_k", (1, 1, tb, 32), dtype=io_dtype),
            ]
        else:
            raise ValueError(f"Unknown VE variant: {variant}")

        with torch.no_grad():
            tr = _trace_module(mod, ex)
        m = ct.convert(
            tr,
            inputs=inputs,
            outputs=[ct.TensorType("denoised_latent", dtype=io_dtype)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        m = _quantize_w8(m, quantize_w8)
        p = out_dir / f"tmp_{variant}_{fn_name}.mlpackage"
        if p.exists(): shutil.rmtree(p)
        m.save(str(p))
        pkgs[fn_name] = str(p)

    # For unroll4, note we test single-shot vs 2-pass using same half-graph or separate!
    # Wait: for accurate unroll4 (steps 0..3 and 4..7), emit two halves if needed.
    _save_and_compile_multifunction(pkgs, "t128_l128", variant, out_dir)
    if variant == "ve_unroll4_fp16":
        # Build second half (steps 4..7) with identical topology so quality stays exact!
        pkgs2 = {}
        for fn_name, tb, lb in VE_BUCKETS:
            mod2 = VEHoistedUnrolledWrapper(core, T=tb, L=lb, step_indices=[4, 5, 6, 7], total_steps=8, xt_fp32_accum=True).eval()
            ex2 = (
                torch.zeros(1, 144, 1, lb),
                torch.zeros(4, 8, 64, tb), torch.zeros(4, 8, tb, 64),
                torch.zeros(4, 2, 128, 50), torch.zeros(4, 2, 50, 128),
                torch.ones(1, 1, 1, lb), torch.zeros(1, 1, 1, tb),
                torch.ones(1, 1, lb, 32), torch.zeros(1, 1, lb, 32),
                torch.ones(1, 1, tb, 32), torch.zeros(1, 1, tb, 32),
            )
            inputs2 = [
                ct.TensorType("noisy_latent", (1, 144, 1, lb), dtype=io_dtype),
                ct.TensorType("text_k_all", (4, 8, 64, tb), dtype=io_dtype),
                ct.TensorType("text_v_all", (4, 8, tb, 64), dtype=io_dtype),
                ct.TensorType("style_k_all", (4, 2, 128, 50), dtype=io_dtype),
                ct.TensorType("style_v_all", (4, 2, 50, 128), dtype=io_dtype),
                ct.TensorType("latent_mask", (1, 1, 1, lb), dtype=io_dtype),
                ct.TensorType("k_bias", (1, 1, 1, tb), dtype=io_dtype),
                ct.TensorType("cos_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("sin_q", (1, 1, lb, 32), dtype=io_dtype),
                ct.TensorType("cos_k", (1, 1, tb, 32), dtype=io_dtype),
                ct.TensorType("sin_k", (1, 1, tb, 32), dtype=io_dtype),
            ]
            with torch.no_grad():
                tr2 = _trace_module(mod2, ex2)
            m2 = ct.convert(
                tr2, inputs=inputs2, outputs=[ct.TensorType("denoised_latent", dtype=io_dtype)],
                minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16, skip_model_load=True,
            )
            p2 = out_dir / f"tmp_{variant}_b_{fn_name}.mlpackage"
            if p2.exists(): shutil.rmtree(p2)
            m2.save(str(p2))
            pkgs2[fn_name] = str(p2)
        _save_and_compile_multifunction(pkgs2, "t128_l128", f"{variant}_h2", out_dir)
    print(f"Built {variant}.mlmodelc in {time.perf_counter()-t0:.1f}s", flush=True)


def install_production_bundle(
    out_dir: pathlib.Path,
    onnx_root: pathlib.Path,
    target_dir: pathlib.Path,
) -> None:
    """Copy the production Path B+2 Pure-ANE bundle (plus optional W8 VE) into `target_dir`."""
    required_items = [
        out_dir / "DurationPredictor_v2.mlmodelc",
        out_dir / "TextEncoder_v2.mlmodelc",
        out_dir / "CondPrecompute_v2.mlmodelc",
        out_dir / "ve_unroll8_fp16.mlmodelc",
        out_dir / "Vocoder_v2.mlmodelc",
        out_dir / "dp_char_embed.bin",
        out_dir / "te_char_embed.bin",
        out_dir / "rope_theta.bin",
        onnx_root / "onnx" / "unicode_indexer.json",
        onnx_root / "voice_styles",
    ]
    missing = [str(p) for p in required_items if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required bundle artifacts:\n  " + "\n  ".join(missing))

    optional_items = [out_dir / "ve_unroll8_w8.mlmodelc"]
    stage_dir = target_dir.parent / f".staging-{target_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        for src in required_items + [p for p in optional_items if p.exists()]:
            dst = stage_dir / src.name
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=False)
            else:
                shutil.copy2(src, dst)
        if target_dir.exists():
            backup_dir = target_dir.parent / f".backup-{target_dir.name}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            target_dir.rename(backup_dir)
            try:
                stage_dir.rename(target_dir)
            except Exception:
                backup_dir.rename(target_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir.rename(target_dir)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    total_bytes = sum(f.stat().st_size for f in target_dir.rglob("*") if f.is_file())
    print(f"Installed Supertonic 3 Pure-ANE bundle to {target_dir} ({total_bytes / (1024 * 1024):.1f} MB)", flush=True)


def main(argv: list[str] | None = None) -> int:
    default_install_dir = pathlib.Path.home() / "Library" / "Application Support" / "Skydive" / "models" / "supertonic-3-ane"
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=pathlib.Path, default=DEFAULT_ONNX_DIR)
    ap.add_argument("--onnx-root", type=pathlib.Path, default=DEFAULT_BENCH_ROOT / "onnx_ref")
    ap.add_argument("--gold-dir", type=pathlib.Path, default=DEFAULT_GOLD_DIR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument(
        "--install-bundle",
        nargs="?",
        const=str(default_install_dir),
        default=None,
        help="Install compiled production Path B+2 bundle to target dir (default: ~/Library/Application Support/Skydive/models/supertonic-3-ane)",
    )
    ap.add_argument(
        "--targets",
        nargs="+",
        default=["base_submodels", "ve_base_fp16", "ve_hoist_fp16", "ve_unroll8_fp16", "ve_hoist_w8", "ve_unroll8_w8", "vocoder_w8"],
    )
    args = ap.parse_args(argv)

    if args.install_bundle is not None:
        install_production_bundle(
            out_dir=args.out_dir,
            onnx_root=args.onnx_root,
            target_dir=pathlib.Path(args.install_bundle).expanduser(),
        )
        return 0

    if args.skip_parity and not args.parity_only:
        dp_inits = load_onnx_inits(args.onnx_dir / "duration_predictor.onnx")
        te_inits = load_onnx_inits(args.onnx_dir / "text_encoder.onnx")
        ve_inits = load_onnx_inits(args.onnx_dir / "vector_estimator.onnx")
        vo_inits = load_onnx_inits(args.onnx_dir / "vocoder.onnx")
        theta = ve_inits["vector_estimator.tts.ttl.vector_field.main_blocks.3.attn.theta"]
    else:
        dp_inits, te_inits, ve_inits, vo_inits, theta = run_parity_gate(args.onnx_dir, args.gold_dir)
    if args.parity_only:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    theta.astype(np.float32).tofile(args.out_dir / "rope_theta.bin")
    te_mm = load_onnx_matmul_map(args.onnx_dir / "text_encoder.onnx")
    ve_mm = load_onnx_matmul_map(args.onnx_dir / "vector_estimator.onnx")

    total = len(args.targets)
    for idx, t in enumerate(args.targets, start=1):
        sys.stderr.write(f"[macq:progress] {idx}/{total} msg=building {t}\n")
        sys.stderr.flush()
        if t == "base_submodels":
            build_duration_predictor(dp_inits, args.out_dir)
            build_text_encoder(te_inits, te_mm, args.out_dir)
            build_vocoder(vo_inits, args.out_dir, quantize_w8=False)
            build_cond_precompute(ve_inits, ve_mm, args.out_dir)
        elif t == "vocoder_w8":
            build_vocoder(vo_inits, args.out_dir, quantize_w8=True)
        else:
            build_ve_variant(t, ve_inits, ve_mm, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
