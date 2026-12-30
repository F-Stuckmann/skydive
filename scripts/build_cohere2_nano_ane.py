#!/usr/bin/env python3
"""Compiles Cohere Transcribe 2 Nano (`CohereLabs/cohere-transcribe-2.0-nano`) into a
Pure-ANE CoreML V2 bundle:
  - `CohereEncoder_v2.mlmodelc` (multi-function: `encode_10s`, `encode_20s`, `encode_35s`)
    with folded BatchNorm, fused `encoder_bridge -> cross_k/cross_v`, NCHW 4D layout,
    FP16-safe RMSNorm, and INT8 per-channel linear-symmetric weights.
  - `CohereDecoder_v2.mlmodelc` (multi-function: `prefill` B=1/T=5, `decode_b1` B=1/T=1,
    `decode_b4` B=4/T=1) with explicit KV cache I/O (zero MLState beam-reorder overhead)
    and fixed `MAX_ENC_FRAMES = 440` static shape for zero dynamic-shape ANE fallback.
  - `decoder_token_embeddings.bin` (FP16 `[16384, 1024]`) + tokenizer/config files.

Includes a mandatory pre-export PyTorch numerical parity gate against HuggingFace
`CohereAsrV2ForConditionalGeneration` before CoreML conversion.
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
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "models" / "cohere-transcribe-2.0-nano-ane"
COHERE_SNAP_ROOT = (
    pathlib.Path.home()
    / ".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots"
)

# Model dimensions (Cohere Transcribe 2 Nano)
NUM_MEL_BINS = 128
ENC_DIM = 768
ENC_FF = 2304
ENC_HEADS = 8
ENC_HEAD_DIM = ENC_DIM // ENC_HEADS  # 96
ENC_LAYERS = 24
ENC_CONV_KERNEL = 9
SUB_CHANNELS = 256
SUB_FACTOR = 8

DEC_DIM = 1024
DEC_FF = 3072
DEC_HEADS = 8
DEC_KV_HEADS = 4
DEC_HEAD_DIM = 128
DEC_LAYERS = 4
VOCAB_SIZE = 16384
ROPE_THETA = 10000.0

# Static buckets / limits
ENCODER_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("encode_10s", 1024, 128),
    ("encode_20s", 2048, 256),
    ("encode_35s", 3520, 440),
)
MAX_ENC_FRAMES = 440
MAX_DEC_SEQ = 192
PREFILL_T = 6

# Scale-invariant FP16-safe RMSNorm constants:
# Normalizing by per-vector amax keeps xs in [-1, 1] so mean(xs^2) >= 1/C >> fp16 subnormal
# and never overflows FP16 (even when encoder hidden states reach ~800+).
FP16_SAFE_NORM_EPS = 1e-6
FP16_SAFE_NORM_MIN_AMAX = 1e-4


# ---------------------------------------------------------------------------
# Shared algebraic & shape helpers (imported by eval & unit tests)
# ---------------------------------------------------------------------------

def fold_batchnorm_into_conv1d(
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold eval BatchNorm1d into Conv1d weight & bias identically."""
    w = conv_w.to(torch.float32)
    b = conv_b.to(torch.float32) if conv_b is not None else torch.zeros(w.shape[0], dtype=torch.float32)
    gamma = bn_w.to(torch.float32)
    beta = bn_b.to(torch.float32)
    mean = bn_mean.to(torch.float32)
    var = bn_var.to(torch.float32).clamp_min(0.0)

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    w_folded = w * scale.view(-1, *([1] * (w.ndim - 1)))
    b_folded = (b - mean) * scale + beta
    return w_folded, b_folded


def fold_bridge_into_cross_kv(
    bridge_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse bias-free encoder_bridge [1024, 768] into cross-attn K/V [1024, 1024] -> [1024, 768]."""
    bw = bridge_w.to(torch.float32)
    fk = torch.matmul(k_w.to(torch.float32), bw)
    fv = torch.matmul(v_w.to(torch.float32), bw)
    return fk, fv


def conv_out_len(length: int, kernel_size: int = 3, stride: int = 2, padding: int = 1) -> int:
    """Exact match for CohereAsrV2EncoderSubsamplingConv2D._get_output_length."""
    if length <= 0:
        return 0
    return max(0, (length + 2 * padding - kernel_size) // stride + 1)


def valid_mel_frame_count(
    feats_time_len: int,
    attention_mask: Any | None,
    max_mel_frames: int = ENCODER_BUCKETS[-1][1],
) -> int:
    """Return true valid mel frame count excluding trailing False pad frames in attention_mask."""
    if attention_mask is not None:
        arr = np.asarray(attention_mask)
        if arr.size > 0:
            raw_valid = int(arr.sum())
            return max(0, min(raw_valid, int(feats_time_len), int(max_mel_frames)))
    return max(0, min(int(feats_time_len), int(max_mel_frames)))


def select_encoder_bucket(num_mel_frames: int) -> tuple[str, int, int]:
    """Pick smallest static encoder bucket covering `num_mel_frames` (clamping to 35s max)."""
    for name, t_mel, t_enc in ENCODER_BUCKETS:
        if num_mel_frames <= t_mel:
            return name, t_mel, t_enc
    return ENCODER_BUCKETS[-1]


def build_subsampling_masks(
    valid_mel_frames: int,
    bucket_mel_frames: int,
) -> dict[str, np.ndarray]:
    """Build static FP16 masks matching NeMo/Cohere Conv2D subsampling padding masks."""
    valid = max(0, min(valid_mel_frames, bucket_mel_frames))
    t0 = bucket_mel_frames
    t1 = conv_out_len(t0)
    t2 = conv_out_len(t1)
    t_enc = conv_out_len(t2)

    l1 = conv_out_len(valid)
    l2 = conv_out_len(l1)
    l_enc = conv_out_len(l2)

    def _mask_1d(total: int, count: int, shape: tuple[int, ...]) -> np.ndarray:
        arr = np.zeros(total, dtype=np.float16)
        if count > 0:
            arr[: min(count, total)] = 1.0
        return arr.reshape(shape)

    enc_valid = _mask_1d(t_enc, l_enc, (1, 1, 1, t_enc))
    enc_bias = np.where(enc_valid > 0.5, 0.0, -1e4).astype(np.float16)
    return {
        "sub_mask_0": _mask_1d(t0, valid, (1, 1, t0, 1)),
        "sub_mask_1": _mask_1d(t1, l1, (1, 1, t1, 1)),
        "sub_mask_2": _mask_1d(t2, l2, (1, 1, t2, 1)),
        "enc_valid_mask": enc_valid,
        "enc_attn_bias": enc_bias,
        "valid_enc_frames": np.int64(l_enc),
    }


def build_rope_tables(seq_len: int, head_dim: int, theta: float = ROPE_THETA) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact RoPE cos/sin tables of shape `[1, 1, seq_len, head_dim]` in float32."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).reshape(1, 1, seq_len, head_dim).astype(np.float32)
    sin = np.sin(emb).reshape(1, 1, seq_len, head_dim).astype(np.float32)
    return cos, sin


def reorder_beam_kv(kv: np.ndarray, beam_indices: list[int] | np.ndarray) -> np.ndarray:
    """Gather KV cache `[B, L, H, S, D]` along batch dim for beam search reordering."""
    idx = np.asarray(beam_indices, dtype=np.int64)
    return np.ascontiguousarray(kv[idx])


def _conv1x1(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    out_c, in_c = weight.shape
    c = nn.Conv2d(in_c, out_c, kernel_size=1, bias=(bias is not None))
    c.weight = nn.Parameter(weight.to(torch.float32).view(out_c, in_c, 1, 1).contiguous())
    if bias is not None:
        c.bias = nn.Parameter(bias.to(torch.float32).contiguous())
    return c


class RMSNormNCHW(nn.Module):
    """Scale-invariant FP16-safe ANE-native RMSNorm on channel dim=1 of `[B, C, 1, T]` tensors."""

    def __init__(self, weight: torch.Tensor, eps: float = FP16_SAFE_NORM_EPS, min_amax: float = FP16_SAFE_NORM_MIN_AMAX):
        super().__init__()
        self.eps = eps
        self.min_amax = min_amax
        self.register_buffer("weight", weight.to(torch.float32).view(1, -1, 1, 1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amax = torch.clamp(x.abs().amax(dim=1, keepdim=True), min=self.min_amax)
        xs = x / amax
        inv_std = torch.rsqrt(xs.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return xs * inv_std * self.weight


class HeadRMSNorm(nn.Module):
    """Scale-invariant FP16-safe per-head RMSNorm on last dim `-1` of `[B, H, T, D]` tensors."""

    def __init__(self, weight: torch.Tensor, eps: float = FP16_SAFE_NORM_EPS, min_amax: float = FP16_SAFE_NORM_MIN_AMAX):
        super().__init__()
        self.eps = eps
        self.min_amax = min_amax
        self.register_buffer("weight", weight.to(torch.float32).view(1, 1, 1, -1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amax = torch.clamp(x.abs().amax(dim=-1, keepdim=True), min=self.min_amax)
        xs = x / amax
        inv_std = torch.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xs * inv_std * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


# ---------------------------------------------------------------------------
# ANE-native Cohere Transcribe 2 Nano Encoder
# ---------------------------------------------------------------------------

class CohereSwiGLUNCHW(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], prefix: str, with_bias: bool):
        super().__init__()
        self.gate_proj = _conv1x1(sd[f"{prefix}.gate_proj.weight"], sd.get(f"{prefix}.gate_proj.bias") if with_bias else None)
        self.up_proj = _conv1x1(sd[f"{prefix}.up_proj.weight"], sd.get(f"{prefix}.up_proj.bias") if with_bias else None)
        self.down_proj = _conv1x1(sd[f"{prefix}.down_proj.weight"], sd.get(f"{prefix}.down_proj.bias") if with_bias else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CohereEncoderBlockV2ANE(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], idx: int):
        super().__init__()
        p = f"encoder.layers.{idx}"
        self.norm_ff1 = RMSNormNCHW(sd[f"{p}.norm_feed_forward1.weight"])
        self.ff1 = CohereSwiGLUNCHW(sd, f"{p}.feed_forward1", with_bias=True)

        self.norm_attn = RMSNormNCHW(sd[f"{p}.norm_self_att.weight"])
        wq = sd[f"{p}.self_attn.linear_q.weight"].to(torch.float32)
        wk = sd[f"{p}.self_attn.linear_k.weight"].to(torch.float32)
        wv = sd[f"{p}.self_attn.linear_v.weight"].to(torch.float32)
        self.qkv = _conv1x1(torch.cat([wq, wk, wv], dim=0))
        self.q_norm = HeadRMSNorm(sd[f"{p}.self_attn.q_norm.weight"])
        self.k_norm = HeadRMSNorm(sd[f"{p}.self_attn.k_norm.weight"])
        self.o_proj = _conv1x1(sd[f"{p}.self_attn.linear_out.weight"], sd[f"{p}.self_attn.linear_out.bias"])
        self.scaling = ENC_HEAD_DIM ** -0.5

        self.norm_conv = RMSNormNCHW(sd[f"{p}.norm_conv.weight"])
        self.pw1 = _conv1x1(sd[f"{p}.conv.pointwise_conv1.weight"].squeeze(-1), sd[f"{p}.conv.pointwise_conv1.bias"])
        dw_w, dw_b = fold_batchnorm_into_conv1d(
            sd[f"{p}.conv.depthwise_conv.weight"],
            sd[f"{p}.conv.depthwise_conv.bias"],
            sd[f"{p}.conv.batch_norm.weight"],
            sd[f"{p}.conv.batch_norm.bias"],
            sd[f"{p}.conv.batch_norm.running_mean"],
            sd[f"{p}.conv.batch_norm.running_var"],
            eps=1e-5,
        )
        self.dw = nn.Conv2d(
            ENC_DIM,
            ENC_DIM,
            kernel_size=(1, ENC_CONV_KERNEL),
            stride=(1, 1),
            padding=(0, ENC_CONV_KERNEL // 2),
            groups=ENC_DIM,
            bias=True,
        )
        self.dw.weight = nn.Parameter(dw_w.unsqueeze(2).contiguous())
        self.dw.bias = nn.Parameter(dw_b.contiguous())
        self.pw2 = _conv1x1(sd[f"{p}.conv.pointwise_conv2.weight"].squeeze(-1), sd[f"{p}.conv.pointwise_conv2.bias"])

        self.norm_ff2 = RMSNormNCHW(sd[f"{p}.norm_feed_forward2.weight"])
        self.ff2 = CohereSwiGLUNCHW(sd, f"{p}.feed_forward2", with_bias=True)

    def forward(
        self,
        x: torch.Tensor,              # [1, 768, 1, T_enc]
        cos: torch.Tensor,            # [1, 1, T_enc, 96]
        sin: torch.Tensor,            # [1, 1, T_enc, 96]
        enc_valid_mask: torch.Tensor, # [1, 1, 1, T_enc]
        enc_attn_bias: torch.Tensor,  # [1, 1, 1, T_enc]
        t_enc: int,
    ) -> torch.Tensor:
        # 1. Macaron FFN 1
        x = x + 0.5 * self.ff1(self.norm_ff1(x))

        # 2. Bidirectional MHSA with QK RMSNorm + RoPE
        h = self.norm_attn(x)
        q, k, v = torch.split(self.qkv(h), [ENC_DIM, ENC_DIM, ENC_DIM], dim=1)
        q = self.q_norm(q.reshape(1, ENC_HEADS, ENC_HEAD_DIM, t_enc).transpose(2, 3))
        k = self.k_norm(k.reshape(1, ENC_HEADS, ENC_HEAD_DIM, t_enc).transpose(2, 3))
        v = v.reshape(1, ENC_HEADS, ENC_HEAD_DIM, t_enc).transpose(2, 3)
        q, k = _apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling + enc_attn_bias
        probs = scores.softmax(dim=-1)
        attn = torch.matmul(probs, v).transpose(2, 3).reshape(1, ENC_DIM, 1, t_enc)
        x = x + self.o_proj(attn)

        # 3. Conformer depthwise conv module (BatchNorm folded into depthwise conv!)
        c = self.pw1(self.norm_conv(x))
        c1, c2 = torch.split(c, [ENC_DIM, ENC_DIM], dim=1)
        c = c1 * torch.sigmoid(c2)  # GLU
        c = c * enc_valid_mask
        c = self.pw2(F.silu(self.dw(c)))
        x = x + c

        # 4. Macaron FFN 2
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return x


class CohereEncoderV2ANE(nn.Module):
    """24-layer FastConformer encoder + fused bridge & 4-layer Cross-KV projections."""

    def __init__(self, sd: dict[str, torch.Tensor], t_mel: int, t_enc: int):
        super().__init__()
        self.t_mel = t_mel
        self.t_enc = t_enc

        # Subsampling Conv2D stack (3x stride-2 => 8x reduction)
        self.sub_c0 = nn.Conv2d(1, SUB_CHANNELS, kernel_size=3, stride=2, padding=1)
        self.sub_c0.weight = nn.Parameter(sd["encoder.pre_encode.conv.0.weight"].to(torch.float32).contiguous())
        self.sub_c0.bias = nn.Parameter(sd["encoder.pre_encode.conv.0.bias"].to(torch.float32).contiguous())

        self.sub_c2 = nn.Conv2d(SUB_CHANNELS, SUB_CHANNELS, kernel_size=3, stride=2, padding=1, groups=SUB_CHANNELS)
        self.sub_c2.weight = nn.Parameter(sd["encoder.pre_encode.conv.2.weight"].to(torch.float32).contiguous())
        self.sub_c2.bias = nn.Parameter(sd["encoder.pre_encode.conv.2.bias"].to(torch.float32).contiguous())

        self.sub_c3 = nn.Conv2d(SUB_CHANNELS, SUB_CHANNELS, kernel_size=1, stride=1)
        self.sub_c3.weight = nn.Parameter(sd["encoder.pre_encode.conv.3.weight"].to(torch.float32).contiguous())
        self.sub_c3.bias = nn.Parameter(sd["encoder.pre_encode.conv.3.bias"].to(torch.float32).contiguous())

        self.sub_c5 = nn.Conv2d(SUB_CHANNELS, SUB_CHANNELS, kernel_size=3, stride=2, padding=1, groups=SUB_CHANNELS)
        self.sub_c5.weight = nn.Parameter(sd["encoder.pre_encode.conv.5.weight"].to(torch.float32).contiguous())
        self.sub_c5.bias = nn.Parameter(sd["encoder.pre_encode.conv.5.bias"].to(torch.float32).contiguous())

        self.sub_c6 = nn.Conv2d(SUB_CHANNELS, SUB_CHANNELS, kernel_size=1, stride=1)
        self.sub_c6.weight = nn.Parameter(sd["encoder.pre_encode.conv.6.weight"].to(torch.float32).contiguous())
        self.sub_c6.bias = nn.Parameter(sd["encoder.pre_encode.conv.6.bias"].to(torch.float32).contiguous())

        self.sub_out = _conv1x1(sd["encoder.pre_encode.out.weight"], sd["encoder.pre_encode.out.bias"])

        cos_np, sin_np = build_rope_tables(t_enc, ENC_HEAD_DIM)
        self.register_buffer("cos", torch.from_numpy(cos_np))
        self.register_buffer("sin", torch.from_numpy(sin_np))

        self.layers = nn.ModuleList([CohereEncoderBlockV2ANE(sd, i) for i in range(ENC_LAYERS)])
        self.final_norm = RMSNormNCHW(sd["encoder.final_norm.weight"])

        # Fuse bias-free encoder_bridge [1024, 768] directly into all 4 decoder layers' cross K/V!
        bridge_w = sd["transf_decoder._decoder.encoder_bridge.weight"]
        self.cross_kv_projs = nn.ModuleList()
        self.cross_k_norms = nn.ModuleList()
        for j in range(DEC_LAYERS):
            dp = f"transf_decoder._decoder.layers.{j}.cross_attention"
            fk, fv = fold_bridge_into_cross_kv(bridge_w, sd[f"{dp}.k_proj.weight"], sd[f"{dp}.v_proj.weight"])
            self.cross_kv_projs.append(_conv1x1(torch.cat([fk, fv], dim=0)))
            self.cross_k_norms.append(HeadRMSNorm(sd[f"{dp}.k_norm.weight"]))

    def forward(
        self,
        mel_features: torch.Tensor,   # [1, 1, T_mel, 128]
        sub_mask_0: torch.Tensor,     # [1, 1, T_mel, 1]
        sub_mask_1: torch.Tensor,     # [1, 1, T_mel//2, 1]
        sub_mask_2: torch.Tensor,     # [1, 1, T_mel//4, 1]
        enc_valid_mask: torch.Tensor, # [1, 1, 1, T_enc]
        enc_attn_bias: torch.Tensor,  # [1, 1, 1, T_enc]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Subsampling convs match NeMo/Cohere masking after every Conv2d
        h = mel_features * sub_mask_0
        h = F.silu(self.sub_c0(h) * sub_mask_1)
        h = self.sub_c2(h) * sub_mask_2
        h = F.silu(self.sub_c3(h) * sub_mask_2)
        h = self.sub_c5(h) * enc_valid_mask.transpose(2, 3)
        h = F.silu(self.sub_c6(h) * enc_valid_mask.transpose(2, 3))

        # Flatten [1, 256, T_enc, 16] -> [1, 4096, 1, T_enc] preserving (C outer, F inner) order
        h = h.permute(0, 1, 3, 2).reshape(1, SUB_CHANNELS * (NUM_MEL_BINS // SUB_FACTOR), 1, self.t_enc)
        x = self.sub_out(h)  # [1, 768, 1, T_enc]

        for blk in self.layers:
            x = blk(x, self.cos, self.sin, enc_valid_mask, enc_attn_bias, self.t_enc)
        x = self.final_norm(x)

        # Fused bridge + Cross-Attention K/V projections + per-head k_norm once per utterance
        ck_list = []
        cv_list = []
        for proj, kn in zip(self.cross_kv_projs, self.cross_k_norms):
            k, v = torch.split(proj(x), [DEC_DIM, DEC_DIM], dim=1)
            k = kn(k.reshape(1, DEC_HEADS, DEC_HEAD_DIM, self.t_enc).transpose(2, 3)).transpose(2, 3)  # [1, 8, 128, T_enc]
            v = v.reshape(1, DEC_HEADS, DEC_HEAD_DIM, self.t_enc).transpose(2, 3)                     # [1, 8, T_enc, 128]
            ck_list.append(k)
            cv_list.append(v)
        return torch.cat(ck_list, dim=0), torch.cat(cv_list, dim=0)


# ---------------------------------------------------------------------------
# ANE-native Cohere Transcribe 2 Nano Decoder (explicit KV cache, B=1 or B=4)
# ---------------------------------------------------------------------------

class CohereDecoderBlockV2ANE(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], idx: int):
        super().__init__()
        p = f"transf_decoder._decoder.layers.{idx}"
        self.self_norm = RMSNormNCHW(sd[f"{p}.self_norm.weight"])
        self.self_q = _conv1x1(sd[f"{p}.self_attention.q_proj.weight"])
        wk = sd[f"{p}.self_attention.k_proj.weight"].to(torch.float32)
        wv = sd[f"{p}.self_attention.v_proj.weight"].to(torch.float32)
        self.self_kv = _conv1x1(torch.cat([wk, wv], dim=0))
        self.self_q_norm = HeadRMSNorm(sd[f"{p}.self_attention.q_norm.weight"])
        self.self_k_norm = HeadRMSNorm(sd[f"{p}.self_attention.k_norm.weight"])
        self.self_o = _conv1x1(sd[f"{p}.self_attention.o_proj.weight"])

        self.cross_norm = RMSNormNCHW(sd[f"{p}.cross_norm.weight"])
        self.cross_q = _conv1x1(sd[f"{p}.cross_attention.q_proj.weight"])
        self.cross_q_norm = HeadRMSNorm(sd[f"{p}.cross_attention.q_norm.weight"])
        self.cross_o = _conv1x1(sd[f"{p}.cross_attention.o_proj.weight"])

        self.ffn_norm = RMSNormNCHW(sd[f"{p}.ffn_norm.weight"])
        self.ffn = CohereSwiGLUNCHW(sd, f"{p}.ffn", with_bias=False)
        self.scaling = DEC_HEAD_DIM ** -0.5


class CohereDecoderV2ANE(nn.Module):
    """4-layer GQA decoder with pre-fused encoder Cross-KV and explicit KV cache I/O."""

    def __init__(self, sd: dict[str, torch.Tensor], batch_size: int, seq_len: int):
        super().__init__()
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.blocks = nn.ModuleList([CohereDecoderBlockV2ANE(sd, i) for i in range(DEC_LAYERS)])
        self.final_norm = RMSNormNCHW(sd["transf_decoder._decoder.final_norm.weight"])
        emb_w = sd["transf_decoder._decoder.embedding.token_embedding.weight"]  # [16384, 1024]
        self.lm_head = _conv1x1(emb_w)

    def forward(
        self,
        input_embeds: torch.Tensor,    # [B, 1024, 1, T]
        cross_k: torch.Tensor,         # [4, 8, 128, MAX_ENC_FRAMES]
        cross_v: torch.Tensor,         # [4, 8, MAX_ENC_FRAMES, 128]
        cross_attn_bias: torch.Tensor, # [1, 1, 1, MAX_ENC_FRAMES]
        past_k: torch.Tensor,          # [B, 4, 4, MAX_DEC_SEQ, 128]
        past_v: torch.Tensor,          # [B, 4, 4, MAX_DEC_SEQ, 128]
        cos: torch.Tensor,             # [1, 1, T, 128]
        sin: torch.Tensor,             # [1, 1, T, 128]
        self_attn_bias: torch.Tensor,  # [1, 1, T, MAX_DEC_SEQ]
        write_mask: torch.Tensor,      # [1, 1, MAX_DEC_SEQ, T]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch_size
        T = self.seq_len
        x = input_embeds
        keep = 1.0 - write_mask.sum(dim=-1, keepdim=True)  # [1, 1, MAX_DEC_SEQ, 1]

        new_ks = []
        new_vs = []
        kv_dim = DEC_KV_HEADS * DEC_HEAD_DIM  # 512

        for j, blk in enumerate(self.blocks):
            # 1. Causal GQA Self-Attention with QK RMSNorm + RoPE
            h = blk.self_norm(x)
            q = blk.self_q_norm(blk.self_q(h).reshape(B, DEC_HEADS, DEC_HEAD_DIM, T).transpose(2, 3))
            k, v = torch.split(blk.self_kv(h), [kv_dim, kv_dim], dim=1)
            k = blk.self_k_norm(k.reshape(B, DEC_KV_HEADS, DEC_HEAD_DIM, T).transpose(2, 3))
            v = v.reshape(B, DEC_KV_HEADS, DEC_HEAD_DIM, T).transpose(2, 3)
            q, k = _apply_rope(q, k, cos, sin)

            kc = past_k[:, j] * keep + torch.matmul(write_mask, k)
            vc = past_v[:, j] * keep + torch.matmul(write_mask, v)
            new_ks.append(kc.unsqueeze(1))
            new_vs.append(vc.unsqueeze(1))

            # Expand KV heads (4 -> 8) for GQA
            k_rep = kc.unsqueeze(2).expand(B, DEC_KV_HEADS, 2, MAX_DEC_SEQ, DEC_HEAD_DIM).reshape(B, DEC_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM)
            v_rep = vc.unsqueeze(2).expand(B, DEC_KV_HEADS, 2, MAX_DEC_SEQ, DEC_HEAD_DIM).reshape(B, DEC_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM)

            sa_scores = torch.matmul(q, k_rep.transpose(2, 3)) * blk.scaling + self_attn_bias
            sa_out = torch.matmul(sa_scores.softmax(dim=-1), v_rep).transpose(2, 3).reshape(B, DEC_DIM, 1, T)
            x = x + blk.self_o(sa_out)

            # 2. Cross-Attention reusing pre-fused encoder K/V
            h2 = blk.cross_norm(x)
            cq = blk.cross_q_norm(blk.cross_q(h2).reshape(B, DEC_HEADS, DEC_HEAD_DIM, T).transpose(2, 3))
            ck = cross_k[j : j + 1]  # [1, 8, 128, MAX_ENC_FRAMES]
            cv = cross_v[j : j + 1]  # [1, 8, MAX_ENC_FRAMES, 128]
            ca_scores = torch.matmul(cq, ck) * blk.scaling + cross_attn_bias
            ca_out = torch.matmul(ca_scores.softmax(dim=-1), cv).transpose(2, 3).reshape(B, DEC_DIM, 1, T)
            x = x + blk.cross_o(ca_out)

            # 3. SwiGLU FFN
            x = x + blk.ffn(blk.ffn_norm(x))

        # Tail-only LM head on prefill
        tail = x[:, :, :, -1:] if T > 1 else x
        logits = self.lm_head(self.final_norm(tail)).reshape(B, VOCAB_SIZE)
        return logits, torch.cat(new_ks, dim=1), torch.cat(new_vs, dim=1)


# ---------------------------------------------------------------------------
# Parity Gate & CoreML Export
# ---------------------------------------------------------------------------

def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def run_parity_gate(snap_dir: pathlib.Path, sd: dict[str, torch.Tensor]) -> None:
    """Verify ANE PyTorch wrappers match HuggingFace CohereAsrV2ForConditionalGeneration (FP32)."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    print("Running pre-export numerical parity gate vs HuggingFace FP32...", flush=True)
    processor = AutoProcessor.from_pretrained(str(snap_dir))
    hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(snap_dir), dtype=torch.float32).eval()

    wav_path = REPO_ROOT / "Benchmarks/samples/flagged/20261228T112809Z-db5bf7/utterance.wav"
    if wav_path.exists():
        inputs = processor.apply_transcription_request(str(wav_path), language=None, transcript_mode="clean")
        mel_raw = inputs["input_features"].to(torch.float32)  # [1, T_raw, 128]
        prompt_ids = inputs["decoder_input_ids"].to(torch.long)  # [1, 6]
        valid_mel = valid_mel_frame_count(int(mel_raw.shape[1]), inputs.get("attention_mask"))
    else:
        torch.manual_seed(0)
        mel_raw = torch.randn(1, 500, NUM_MEL_BINS, dtype=torch.float32)
        prompt_ids = torch.tensor([[13764, 7, 4, 5, 222, 21]], dtype=torch.long)
        valid_mel = 500

    bname, t_mel, t_enc = select_encoder_bucket(valid_mel)
    mel_pad = torch.zeros(1, t_mel, NUM_MEL_BINS, dtype=torch.float32)
    mel_pad[:, :valid_mel, :] = mel_raw[:, :valid_mel, :]
    attn_mask = torch.zeros(1, t_mel, dtype=torch.long)
    attn_mask[:, :valid_mel] = 1

    with torch.inference_mode():
        hf_enc = hf_model.model.encoder(input_features=mel_pad, attention_mask=attn_mask)
        hf_proj = hf_model.model.multi_modal_projector(hf_enc.last_hidden_state)
        hf_dec = hf_model.model.decoder(
            input_ids=prompt_ids,
            encoder_hidden_states=hf_proj,
            encoder_attention_mask=hf_enc.attention_mask,
            use_cache=False,
        )
        hf_logits = hf_model.get_output_embeddings()(hf_dec.last_hidden_state[:, -1:, :]).squeeze(1)  # [1, V]

        # Extract HF reference cross K/V
        hf_ck, hf_cv = [], []
        for j, layer in enumerate(hf_model.model.decoder.layers):
            ca = layer.encoder_attn
            k = ca.k_norm(ca.k_proj(hf_proj).view(1, t_enc, DEC_HEADS, DEC_HEAD_DIM)).transpose(1, 2).transpose(2, 3)
            v = ca.v_proj(hf_proj).view(1, t_enc, DEC_HEADS, DEC_HEAD_DIM).transpose(1, 2)
            hf_ck.append(k)
            hf_cv.append(v)
        hf_ck_t = torch.cat(hf_ck, dim=0)
        hf_cv_t = torch.cat(hf_cv, dim=0)

        # Run ANE PyTorch encoder
        masks = build_subsampling_masks(valid_mel, t_mel)
        ane_enc = CohereEncoderV2ANE(sd, t_mel=t_mel, t_enc=t_enc).eval()
        ane_ck, ane_cv = ane_enc(
            mel_pad.unsqueeze(1),
            torch.from_numpy(masks["sub_mask_0"].astype(np.float32)),
            torch.from_numpy(masks["sub_mask_1"].astype(np.float32)),
            torch.from_numpy(masks["sub_mask_2"].astype(np.float32)),
            torch.from_numpy(masks["enc_valid_mask"].astype(np.float32)),
            torch.from_numpy(masks["enc_attn_bias"].astype(np.float32)),
        )
        l_enc = int(masks["valid_enc_frames"])
        cos_k = _cosine(hf_ck_t[:, :, :, :l_enc], ane_ck[:, :, :, :l_enc])
        cos_v = _cosine(hf_cv_t[:, :, :l_enc, :], ane_cv[:, :, :l_enc, :])

        # Pad to MAX_ENC_FRAMES and run ANE PyTorch prefill decoder
        ck_pad = torch.zeros(DEC_LAYERS, DEC_HEADS, DEC_HEAD_DIM, MAX_ENC_FRAMES, dtype=torch.float32)
        cv_pad = torch.zeros(DEC_LAYERS, DEC_HEADS, MAX_ENC_FRAMES, DEC_HEAD_DIM, dtype=torch.float32)
        ck_pad[:, :, :, :t_enc] = ane_ck
        cv_pad[:, :, :t_enc, :] = ane_cv
        cross_bias = torch.full((1, 1, 1, MAX_ENC_FRAMES), -1e4, dtype=torch.float32)
        cross_bias[:, :, :, :l_enc] = 0.0

        emb_w = sd["transf_decoder._decoder.embedding.token_embedding.weight"].to(torch.float32)
        t_len = int(prompt_ids.shape[1])
        in_emb = emb_w[prompt_ids[0]].transpose(0, 1).reshape(1, DEC_DIM, 1, t_len)
        cos_np, sin_np = build_rope_tables(MAX_DEC_SEQ, DEC_HEAD_DIM)
        sa_bias = torch.full((1, 1, t_len, MAX_DEC_SEQ), -1e4, dtype=torch.float32)
        for r in range(t_len):
            sa_bias[0, 0, r, : r + 1] = 0.0
        w_mask = torch.zeros(1, 1, MAX_DEC_SEQ, t_len, dtype=torch.float32)
        for r in range(t_len):
            w_mask[0, 0, r, r] = 1.0

        ane_dec = CohereDecoderV2ANE(sd, batch_size=1, seq_len=t_len).eval()
        ane_logits, _, _ = ane_dec(
            in_emb,
            ck_pad,
            cv_pad,
            cross_bias,
            torch.zeros(1, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM),
            torch.zeros(1, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM),
            torch.from_numpy(cos_np[:, :, :t_len, :]),
            torch.from_numpy(sin_np[:, :, :t_len, :]),
            sa_bias,
            w_mask,
        )
        cos_l = _cosine(hf_logits, ane_logits)
        top_hf = int(hf_logits.argmax(-1).item())
        top_ane = int(ane_logits.argmax(-1).item())

    print(
        f"Parity ({bname}, valid_mel={valid_mel}, valid_enc={l_enc}, prompt={prompt_ids.tolist()}): "
        f"cos_k={cos_k:.6f} cos_v={cos_v:.6f} cos_logits={cos_l:.6f} top1=({top_hf} vs {top_ane})",
        flush=True,
    )
    if cos_k < 0.999 or cos_v < 0.999 or cos_l < 0.999 or top_hf != top_ane:
        raise RuntimeError(
            f"Parity gate FAILED: cos_k={cos_k:.6f} cos_v={cos_v:.6f} cos_logits={cos_l:.6f} "
            f"top_hf={top_hf} top_ane={top_ane}"
        )


def _export_embeddings(sd: dict[str, torch.Tensor], out_dir: pathlib.Path) -> None:
    emb = sd["transf_decoder._decoder.embedding.token_embedding.weight"].to(torch.float16).cpu().numpy()
    dst = out_dir / "decoder_token_embeddings.bin"
    dst.write_bytes(emb.tobytes())
    print(f"Wrote {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MiB, shape={emb.shape})", flush=True)


def _quantize_if_enabled(mlmodel: Any, quantize_int8: bool) -> Any:
    import coremltools as ct

    if not quantize_int8:
        return mlmodel
    qcfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    )
    return ct.optimize.coreml.linear_quantize_weights(mlmodel, qcfg)


def _trace_module(mod: nn.Module, ex: tuple[torch.Tensor, ...]) -> Any:
    """Compat helper: torch.jit.trace was moved to torch.jit._trace.trace in PyTorch 2.16."""
    trace_fn = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    return trace_fn(mod, ex)


def build_encoder_v2(sd: dict[str, torch.Tensor], out_dir: pathlib.Path, quantize_int8: bool = True) -> None:
    import coremltools as ct

    t0 = time.perf_counter()
    paths: dict[str, str] = {}
    for fn_name, t_mel, t_enc in ENCODER_BUCKETS:
        print(f"Tracing & converting CohereEncoder_v2/{fn_name} (T_mel={t_mel} -> T_enc={t_enc})...", flush=True)
        mod = CohereEncoderV2ANE(sd, t_mel=t_mel, t_enc=t_enc).eval()
        ex = (
            torch.zeros(1, 1, t_mel, NUM_MEL_BINS),
            torch.ones(1, 1, t_mel, 1),
            torch.ones(1, 1, t_mel // 2, 1),
            torch.ones(1, 1, t_mel // 4, 1),
            torch.ones(1, 1, 1, t_enc),
            torch.zeros(1, 1, 1, t_enc),
        )
        with torch.no_grad():
            traced = _trace_module(mod, ex)
        m = ct.convert(
            traced,
            inputs=[
                ct.TensorType("mel_features", (1, 1, t_mel, NUM_MEL_BINS), dtype=np.float16),
                ct.TensorType("sub_mask_0", (1, 1, t_mel, 1), dtype=np.float16),
                ct.TensorType("sub_mask_1", (1, 1, t_mel // 2, 1), dtype=np.float16),
                ct.TensorType("sub_mask_2", (1, 1, t_mel // 4, 1), dtype=np.float16),
                ct.TensorType("enc_valid_mask", (1, 1, 1, t_enc), dtype=np.float16),
                ct.TensorType("enc_attn_bias", (1, 1, 1, t_enc), dtype=np.float16),
            ],
            outputs=[
                ct.TensorType("cross_k", dtype=np.float16),
                ct.TensorType("cross_v", dtype=np.float16),
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        m = _quantize_if_enabled(m, quantize_int8)
        pkg = out_dir / f"tmp_CohereEncoder_v2_{fn_name}.mlpackage"
        if pkg.exists():
            shutil.rmtree(pkg)
        m.save(str(pkg))
        paths[fn_name] = str(pkg)

    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name, p in paths.items():
        desc.add_function(p, src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = "encode_10s"
    merged = out_dir / "CohereEncoder_v2.mlpackage"
    if merged.exists():
        shutil.rmtree(merged)
    ct.utils.save_multifunction(desc, str(merged))
    for p in paths.values():
        shutil.rmtree(p)

    dst_mlc = out_dir / "CohereEncoder_v2.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(merged), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(merged)
    print(f"Built CohereEncoder_v2.mlmodelc in {time.perf_counter() - t0:.1f}s", flush=True)


def build_decoder_v2(sd: dict[str, torch.Tensor], out_dir: pathlib.Path, quantize_int8: bool = True) -> None:
    import coremltools as ct

    t0 = time.perf_counter()
    specs = [
        ("prefill", 1, PREFILL_T),
        ("decode_b1", 1, 1),
        ("decode_b4", 4, 1),
    ]
    paths: dict[str, str] = {}
    for fn_name, bsz, t_len in specs:
        print(
            f"Tracing & converting CohereDecoder_v2/{fn_name} (B={bsz}, T={t_len}, int8={quantize_int8})...",
            flush=True,
        )
        mod = CohereDecoderV2ANE(sd, batch_size=bsz, seq_len=t_len).eval()
        ex = (
            torch.zeros(bsz, DEC_DIM, 1, t_len),
            torch.zeros(DEC_LAYERS, DEC_HEADS, DEC_HEAD_DIM, MAX_ENC_FRAMES),
            torch.zeros(DEC_LAYERS, DEC_HEADS, MAX_ENC_FRAMES, DEC_HEAD_DIM),
            torch.zeros(1, 1, 1, MAX_ENC_FRAMES),
            torch.zeros(bsz, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM),
            torch.zeros(bsz, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM),
            torch.ones(1, 1, t_len, DEC_HEAD_DIM),
            torch.zeros(1, 1, t_len, DEC_HEAD_DIM),
            torch.zeros(1, 1, t_len, MAX_DEC_SEQ),
            torch.zeros(1, 1, MAX_DEC_SEQ, t_len),
        )
        with torch.no_grad():
            traced = _trace_module(mod, ex)
        m = ct.convert(
            traced,
            inputs=[
                ct.TensorType("input_embeds", (bsz, DEC_DIM, 1, t_len), dtype=np.float16),
                ct.TensorType("cross_k", (DEC_LAYERS, DEC_HEADS, DEC_HEAD_DIM, MAX_ENC_FRAMES), dtype=np.float16),
                ct.TensorType("cross_v", (DEC_LAYERS, DEC_HEADS, MAX_ENC_FRAMES, DEC_HEAD_DIM), dtype=np.float16),
                ct.TensorType("cross_attn_bias", (1, 1, 1, MAX_ENC_FRAMES), dtype=np.float16),
                ct.TensorType("past_k", (bsz, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM), dtype=np.float16),
                ct.TensorType("past_v", (bsz, DEC_LAYERS, DEC_KV_HEADS, MAX_DEC_SEQ, DEC_HEAD_DIM), dtype=np.float16),
                ct.TensorType("cos", (1, 1, t_len, DEC_HEAD_DIM), dtype=np.float16),
                ct.TensorType("sin", (1, 1, t_len, DEC_HEAD_DIM), dtype=np.float16),
                ct.TensorType("self_attn_bias", (1, 1, t_len, MAX_DEC_SEQ), dtype=np.float16),
                ct.TensorType("write_mask", (1, 1, MAX_DEC_SEQ, t_len), dtype=np.float16),
            ],
            outputs=[
                ct.TensorType("logits", dtype=np.float16),
                ct.TensorType("present_k", dtype=np.float16),
                ct.TensorType("present_v", dtype=np.float16),
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        m = _quantize_if_enabled(m, quantize_int8)
        pkg = out_dir / f"tmp_CohereDecoder_v2_{fn_name}.mlpackage"
        if pkg.exists():
            shutil.rmtree(pkg)
        m.save(str(pkg))
        paths[fn_name] = str(pkg)

    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name, p in paths.items():
        desc.add_function(p, src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = "decode_b1"
    merged = out_dir / "CohereDecoder_v2.mlpackage"
    if merged.exists():
        shutil.rmtree(merged)
    ct.utils.save_multifunction(desc, str(merged))
    for p in paths.values():
        shutil.rmtree(p)

    dst_mlc = out_dir / "CohereDecoder_v2.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(merged), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(merged)
    print(f"Built CohereDecoder_v2.mlmodelc in {time.perf_counter() - t0:.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Pure-ANE CoreML V2 bundle for Cohere Transcribe 2 Nano.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--encoder-only", action="store_true")
    ap.add_argument("--decoder-only", action="store_true")
    ap.add_argument("--encoder-fp16", action="store_true", help="Skip INT8 weight quantization for encoder.")
    ap.add_argument("--decoder-fp16", action="store_true", help="Skip INT8 weight quantization for decoder.")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args(argv)

    from safetensors.torch import load_file

    snaps = sorted(COHERE_SNAP_ROOT.iterdir())
    if not snaps:
        raise FileNotFoundError(f"Cohere 2 Nano snapshot not found under {COHERE_SNAP_ROOT}")
    snap_dir = snaps[0]
    st_path = snap_dir / "model.safetensors"
    print(f"Loading weights from {st_path}...", flush=True)
    sd = load_file(str(st_path), device="cpu")

    if not args.skip_parity:
        run_parity_gate(snap_dir, sd)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _export_embeddings(sd, out_dir)

    if not args.decoder_only:
        build_encoder_v2(sd, out_dir, quantize_int8=(not args.encoder_fp16))
    if not args.encoder_only:
        build_decoder_v2(sd, out_dir, quantize_int8=(not args.decoder_fp16))

    # Copy tokenizer / processor metadata
    for fname in ["tokenizer.json", "tokenizer_config.json", "processor_config.json", "special_tokens_map.json", "chat_template.jinja", "config.json"]:
        src = snap_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    meta = {
        "schema": 1,
        "model_id": "CohereLabs/cohere-transcribe-2.0-nano",
        "num_mel_bins": NUM_MEL_BINS,
        "enc_dim": ENC_DIM,
        "enc_layers": ENC_LAYERS,
        "enc_heads": ENC_HEADS,
        "enc_head_dim": ENC_HEAD_DIM,
        "dec_dim": DEC_DIM,
        "dec_layers": DEC_LAYERS,
        "dec_heads": DEC_HEADS,
        "dec_kv_heads": DEC_KV_HEADS,
        "dec_head_dim": DEC_HEAD_DIM,
        "vocab_size": VOCAB_SIZE,
        "max_enc_frames": MAX_ENC_FRAMES,
        "max_dec_seq": MAX_DEC_SEQ,
        "prefill_t": PREFILL_T,
        "encoder_buckets": [{"name": n, "t_mel": tm, "t_enc": te} for n, tm, te in ENCODER_BUCKETS],
        "encoder_quant": "fp16" if args.encoder_fp16 else "int8_per_channel",
        "decoder_quant": "fp16" if args.decoder_fp16 else "int8_per_channel",
    }
    (out_dir / "cohere_ane_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Bundle ready at {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
