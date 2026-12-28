#!/usr/bin/env python3
"""Compiles Skydive's V2 Compute-Bound Pure-ANE CoreML Whisper Large v3 Turbo bundle
(`AudioEncoder_v2.mlmodelc` + `TextDecoder_v2.mlmodelc` + `decoder_embeddings.bin`) directly
from real `mlx-community/whisper-large-v3-turbo/weights.safetensors`.

Key microarchitectural optimizations over stock WhisperKit quantized models:
1. Eliminates all 194+40 dual-branch `inlier_palettized + outlier_sparsified` ops -> clean
   single-branch symmetric INT8 per-channel NCHW `1x1` convolutions (horizontally fused QKV).
2. Fuses all 4 decoder layers' Cross-Attention K/V projections directly into the compute-bound
   `T=1500` `AudioEncoder_v2` pass (`AI = 3,000 OP/byte >> ANE ridge`), eliminating 100% of
   redundant `[1, 1280, 1, 1500]` K/V recomputations on every decode token (~1.97 TFLOPs saved!).
3. iOS 18 Multi-Function `TextDecoder_v2.mlmodelc` (`prefill` T=64 + `decode` T=1) with zero-copy
   `MLState` self-attention KV caches (`self_k_0..3`, `self_v_0..3`) and tail-only `lm_head`
   projection — turning 48 serial prompt tokens into ONE batched ANE prefill pass!
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import time

import coremltools as ct
import mlx.core as mx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "models" / "whisper-large-v3-turbo-ane"
DEFAULT_LARGE_OUT_DIR = REPO_ROOT / "experiments" / "models" / "whisper-large-v3-ane"
WHISPER_TURBO_SNAP_ROOT = (
    pathlib.Path.home()
    / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo/snapshots"
)
WHISPER_LARGE_SNAP_ROOT = (
    pathlib.Path.home()
    / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-mlx/snapshots"
)

D_MODEL = 1280
D_FF = 5120
N_HEADS = 20
HEAD_DIM = D_MODEL // N_HEADS  # 64
ENC_LAYERS = 32
DEC_LAYERS = 4
AUDIO_FRAMES = 1500
VOCAB_SIZE = 51866
MAX_DEC_SEQ = 256
PREFILL_T = 64


def conv1x1(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    out_c, in_c = weight.shape
    c = nn.Conv2d(in_c, out_c, 1, bias=(bias is not None))
    c.weight = nn.Parameter(weight.view(out_c, in_c, 1, 1).contiguous())
    if bias is not None:
        c.bias = nn.Parameter(bias.contiguous())
    return c


class LayerNormNCHW(nn.Module):
    """ANE-native LayerNorm operating on channel dim=1 of `[1, C, 1, T]` tensors (zero transposes)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight.view(1, -1, 1, 1).contiguous())
        self.register_buffer("bias", bias.view(1, -1, 1, 1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        # Scale down before squaring to prevent FP16 overflow on large Whisper activations
        inv_std = torch.rsqrt((diff * 0.125).pow(2).mean(dim=1, keepdim=True) + (self.eps * 0.015625)) * 0.125
        return diff * inv_std * self.weight + self.bias


def make_w(raw: dict[str, mx.array], key: str) -> torch.Tensor:
    return torch.from_numpy(np.array(raw[key].astype(mx.float32)))


class WhisperEncoderBlockV2(nn.Module):
    def __init__(self, raw: dict[str, mx.array], idx: int):
        super().__init__()
        p = f"encoder.blocks.{idx}"
        self.ln1 = LayerNormNCHW(make_w(raw, f"{p}.attn_ln.weight"), make_w(raw, f"{p}.attn_ln.bias"))
        wq = make_w(raw, f"{p}.attn.query.weight")
        wk = make_w(raw, f"{p}.attn.key.weight")
        wv = make_w(raw, f"{p}.attn.value.weight")
        bq = make_w(raw, f"{p}.attn.query.bias")
        bk = torch.zeros(D_MODEL, dtype=torch.float32)
        bv = make_w(raw, f"{p}.attn.value.bias")
        self.qkv = conv1x1(torch.cat([wq, wk, wv], dim=0), torch.cat([bq, bk, bv], dim=0))
        self.out_proj = conv1x1(make_w(raw, f"{p}.attn.out.weight"), make_w(raw, f"{p}.attn.out.bias"))

        self.ln2 = LayerNormNCHW(make_w(raw, f"{p}.mlp_ln.weight"), make_w(raw, f"{p}.mlp_ln.bias"))
        self.mlp1 = conv1x1(make_w(raw, f"{p}.mlp1.weight"), make_w(raw, f"{p}.mlp1.bias"))
        self.mlp2 = conv1x1(make_w(raw, f"{p}.mlp2.weight"), make_w(raw, f"{p}.mlp2.bias"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = torch.split(self.qkv(h), [D_MODEL, D_MODEL, D_MODEL], dim=1)
        # Split 20 attention heads into 10 SRAM-resident groups of 2 heads:
        # [1, 2, 1500, 1500] FP16 = 9 MB (+ 9 MB softmax = 18 MB <= 32 MB ANE L2 SRAM!)
        # Eliminates 11.52 GB of DRAM attention score spills across 32 layers -> strictly compute-bound!
        q = q.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES).transpose(2, 3) * 0.125  # [1, 20, 1500, 64]
        k_t = k.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES)                        # [1, 20, 64, 1500]
        v = v.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES).transpose(2, 3)          # [1, 20, 1500, 64]
        q_chunks = torch.split(q, 2, dim=1)
        k_chunks = torch.split(k_t, 2, dim=1)
        v_chunks = torch.split(v, 2, dim=1)
        attn_parts = []
        for qc, kc, vc in zip(q_chunks, k_chunks, v_chunks):
            sc = torch.matmul(qc, kc)
            attn_parts.append(torch.matmul(sc.softmax(dim=-1), vc))
        attn = torch.cat(attn_parts, dim=1).transpose(2, 3).reshape(1, D_MODEL, 1, AUDIO_FRAMES)
        x = x + self.out_proj(attn)

        h2 = self.ln2(x)
        ff = self.mlp2(F.gelu(self.mlp1(h2)))
        return x + ff


def whisper_sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    """Exact OpenAI Whisper sinusoidal positional embeddings `[length, channels]`."""
    assert channels % 2 == 0
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2, dtype=torch.float32))
    scaled_time = torch.arange(length, dtype=torch.float32)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class WhisperAudioEncoderV2(nn.Module):
    """Full 32-layer Whisper AudioEncoder + Fused N-Layer CrossKV Projector."""

    def __init__(self, raw: dict[str, mx.array], dec_layers: int = DEC_LAYERS):
        super().__init__()
        self.dec_layers = int(dec_layers)
        # MLX Conv1d weight layout is (out_c, k, in_c) -> PyTorch Conv2d (out_c, in_c, 1, k)
        c1_w = make_w(raw, "encoder.conv1.weight").permute(0, 2, 1).unsqueeze(2).contiguous()
        c1_b = make_w(raw, "encoder.conv1.bias").contiguous()
        self.conv1 = nn.Conv2d(128, D_MODEL, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
        self.conv1.weight = nn.Parameter(c1_w)
        self.conv1.bias = nn.Parameter(c1_b)

        c2_w = make_w(raw, "encoder.conv2.weight").permute(0, 2, 1).unsqueeze(2).contiguous()
        c2_b = make_w(raw, "encoder.conv2.bias").contiguous()
        self.conv2 = nn.Conv2d(D_MODEL, D_MODEL, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
        self.conv2.weight = nn.Parameter(c2_w)
        self.conv2.bias = nn.Parameter(c2_b)

        # OpenAI Whisper sinusoidal positional embedding: [1500, 1280] -> [1, 1280, 1, 1500]
        pos = whisper_sinusoids(AUDIO_FRAMES, D_MODEL).transpose(0, 1).reshape(1, D_MODEL, 1, AUDIO_FRAMES)
        self.register_buffer("pos_emb", pos.contiguous())

        self.blocks = nn.ModuleList([WhisperEncoderBlockV2(raw, i) for i in range(ENC_LAYERS)])
        self.ln_post = LayerNormNCHW(make_w(raw, "encoder.ln_post.weight"), make_w(raw, "encoder.ln_post.bias"))

        # Fused Cross-Attention K/V projections for ALL decoder layers computed ONCE at T=1500!
        self.cross_kv_projs = nn.ModuleList()
        for j in range(self.dec_layers):
            p = f"decoder.blocks.{j}.cross_attn"
            wk = make_w(raw, f"{p}.key.weight")
            wv = make_w(raw, f"{p}.value.weight")
            bk = torch.zeros(D_MODEL, dtype=torch.float32)
            bv = make_w(raw, f"{p}.value.bias")
            self.cross_kv_projs.append(conv1x1(torch.cat([wk, wv], dim=0), torch.cat([bk, bv], dim=0)))

    def forward(self, melspectrogram_features: torch.Tensor):
        x = F.gelu(self.conv1(melspectrogram_features))
        x = F.gelu(self.conv2(x))
        x = x + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_post(x)  # [1, 1280, 1, 1500]

        ck_list = []
        cv_list = []
        for proj in self.cross_kv_projs:
            k, v = torch.split(proj(x), [D_MODEL, D_MODEL], dim=1)
            # Pre-transpose K to [1, 20, 64, 1500] and V to [1, 20, 1500, 64] for zero-transpose decoder matmul!
            ck_list.append(k.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES))
            cv_list.append(v.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES).transpose(2, 3))
        cross_k = torch.cat(ck_list, dim=0)  # [4, 20, 64, 1500]
        cross_v = torch.cat(cv_list, dim=0)  # [4, 20, 1500, 64]
        return cross_k, cross_v


class WhisperDecoderBlockV2(nn.Module):
    def __init__(self, raw: dict[str, mx.array], idx: int):
        super().__init__()
        p = f"decoder.blocks.{idx}"
        self.ln1 = LayerNormNCHW(make_w(raw, f"{p}.attn_ln.weight"), make_w(raw, f"{p}.attn_ln.bias"))
        wq = make_w(raw, f"{p}.attn.query.weight")
        wk = make_w(raw, f"{p}.attn.key.weight")
        wv = make_w(raw, f"{p}.attn.value.weight")
        bq = make_w(raw, f"{p}.attn.query.bias")
        bk = torch.zeros(D_MODEL, dtype=torch.float32)
        bv = make_w(raw, f"{p}.attn.value.bias")
        self.self_qkv = conv1x1(torch.cat([wq, wk, wv], dim=0), torch.cat([bq, bk, bv], dim=0))
        self.self_out = conv1x1(make_w(raw, f"{p}.attn.out.weight"), make_w(raw, f"{p}.attn.out.bias"))

        self.ln2 = LayerNormNCHW(make_w(raw, f"{p}.cross_attn_ln.weight"), make_w(raw, f"{p}.cross_attn_ln.bias"))
        self.cross_q = conv1x1(make_w(raw, f"{p}.cross_attn.query.weight"), make_w(raw, f"{p}.cross_attn.query.bias"))
        self.cross_out = conv1x1(make_w(raw, f"{p}.cross_attn.out.weight"), make_w(raw, f"{p}.cross_attn.out.bias"))

        self.ln3 = LayerNormNCHW(make_w(raw, f"{p}.mlp_ln.weight"), make_w(raw, f"{p}.mlp_ln.bias"))
        self.mlp1 = conv1x1(make_w(raw, f"{p}.mlp1.weight"), make_w(raw, f"{p}.mlp1.bias"))
        self.mlp2 = conv1x1(make_w(raw, f"{p}.mlp2.weight"), make_w(raw, f"{p}.mlp2.bias"))


class WhisperTextDecoderV2(nn.Module):
    """N-layer Whisper Decoder with zero-copy MLState self-KV cache,
    zero cross-KV recomputation, batched prefill (T=64), optional verify (all_logits=True)."""

    def __init__(
        self,
        raw: dict[str, mx.array],
        seq_len: int,
        dec_layers: int = DEC_LAYERS,
        all_logits: bool = False,
        stacked_state: bool = False,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.dec_layers = int(dec_layers)
        self.all_logits = bool(all_logits)
        self.stacked_state = bool(stacked_state)
        self.blocks = nn.ModuleList([WhisperDecoderBlockV2(raw, i) for i in range(self.dec_layers)])
        if self.stacked_state:
            # Stack all layers into 2 MLState buffers (self_k, self_v) so 32-layer decoders stay well
            # under Apple Neural Engine's per-program IOSurface limit (8 surfaces vs 70!).
            self.register_buffer(
                "self_k", torch.zeros(self.dec_layers, N_HEADS, MAX_DEC_SEQ, HEAD_DIM, dtype=torch.float32)
            )
            self.register_buffer(
                "self_v", torch.zeros(self.dec_layers, N_HEADS, MAX_DEC_SEQ, HEAD_DIM, dtype=torch.float32)
            )
        else:
            for j in range(self.dec_layers):
                self.register_buffer(f"self_k_{j}", torch.zeros(1, N_HEADS, MAX_DEC_SEQ, HEAD_DIM, dtype=torch.float32))
                self.register_buffer(f"self_v_{j}", torch.zeros(1, N_HEADS, MAX_DEC_SEQ, HEAD_DIM, dtype=torch.float32))
        self.ln = LayerNormNCHW(make_w(raw, "decoder.ln.weight"), make_w(raw, "decoder.ln.bias"))
        tok_w = make_w(raw, "decoder.token_embedding.weight")  # [51866, 1280]
        self.lm_head = conv1x1(tok_w)

    def forward(
        self,
        input_embeds: torch.Tensor,   # [1, T, 1280]
        cross_k: torch.Tensor,        # [dec_layers, 20, 64, 1500]
        cross_v: torch.Tensor,        # [dec_layers, 20, 1500, 64]
        attention_mask: torch.Tensor, # [1, 1, T, 256]
        write_mask: torch.Tensor,     # [1, 1, 256, T]
    ) -> torch.Tensor:
        T = self.seq_len
        x = input_embeds.transpose(1, 2).unsqueeze(2)  # [1, 1280, 1, T]
        keep = 1.0 - write_mask.sum(dim=-1, keepdim=True)  # [1, 1, 256, 1]

        new_k_list: list[torch.Tensor] = []
        new_v_list: list[torch.Tensor] = []
        kc_all = self.self_k if self.stacked_state else None
        vc_all = self.self_v if self.stacked_state else None

        for j, blk in enumerate(self.blocks):
            # 1. Self-Attention with single-pass MLState KV update
            h = blk.ln1(x)
            q, k, v = torch.split(blk.self_qkv(h), [D_MODEL, D_MODEL, D_MODEL], dim=1)
            q = q.reshape(1, N_HEADS, HEAD_DIM, T).transpose(2, 3)  # [1, 20, T, 64]
            k = k.reshape(1, N_HEADS, HEAD_DIM, T).transpose(2, 3)  # [1, 20, T, 64]
            v = v.reshape(1, N_HEADS, HEAD_DIM, T).transpose(2, 3)  # [1, 20, T, 64]

            if self.stacked_state:
                kc = kc_all[j : j + 1]
                vc = vc_all[j : j + 1]
                kc_new = kc * keep + torch.matmul(write_mask, k)
                vc_new = vc * keep + torch.matmul(write_mask, v)
                new_k_list.append(kc_new)
                new_v_list.append(vc_new)
            else:
                kc = getattr(self, f"self_k_{j}")
                vc = getattr(self, f"self_v_{j}")
                kc_new = kc * keep + torch.matmul(write_mask, k)
                vc_new = vc * keep + torch.matmul(write_mask, v)
                kc[:, :, :, :] = kc_new
                vc[:, :, :, :] = vc_new

            scores = torch.matmul(q * 0.125, kc_new.transpose(2, 3)) + attention_mask
            sa = torch.matmul(scores.softmax(dim=-1), vc_new)       # [1, 20, T, 64]
            sa = sa.transpose(2, 3).reshape(1, D_MODEL, 1, T)
            x = x + blk.self_out(sa)

            # 2. Cross-Attention using PRECOMPUTED cross_k[j] & cross_v[j] (ZERO k/v projection!)
            h2 = blk.ln2(x)
            cq = blk.cross_q(h2).reshape(1, N_HEADS, HEAD_DIM, T).transpose(2, 3)  # [1, 20, T, 64]
            ck = cross_k[j : j + 1]  # [1, 20, 64, 1500]
            cv = cross_v[j : j + 1]  # [1, 20, 1500, 64]
            c_scores = torch.matmul(cq * 0.125, ck)  # [1, 20, T, 1500]
            ca = torch.matmul(c_scores.softmax(dim=-1), cv)  # [1, 20, T, 64]
            ca = ca.transpose(2, 3).reshape(1, D_MODEL, 1, T)
            x = x + blk.cross_out(ca)

            # 3. FFN
            h3 = blk.ln3(x)
            x = x + blk.mlp2(F.gelu(blk.mlp1(h3)))

        if self.stacked_state:
            self.self_k[:, :, :, :] = torch.cat(new_k_list, dim=0)
            self.self_v[:, :, :, :] = torch.cat(new_v_list, dim=0)

        if self.all_logits:
            # Verify mode: project ALL T positions in parallel for lossless speculative decode!
            all_h = self.ln(x)  # [1, 1280, 1, T]
            return self.lm_head(all_h).squeeze(2).transpose(1, 2)  # [1, T, 51866]

        # Tail-only lm_head: projects ONLY the final token hidden state (64x fewer lm_head FLOPs during prefill!)
        last_h = self.ln(x[:, :, :, -1:])  # [1, 1280, 1, 1]
        logits = self.lm_head(last_h).squeeze(2).transpose(1, 2)  # [1, 1, 51866]
        return logits


def export_embeddings(raw: dict[str, mx.array], out_dir: pathlib.Path) -> None:
    tok_emb = np.array(raw["decoder.token_embedding.weight"].astype(mx.float16))  # [51866, 1280]
    pos_emb = np.array(raw["decoder.positional_embedding"].astype(mx.float16))    # [448, 1280]
    assert tok_emb.shape == (VOCAB_SIZE, D_MODEL), f"Unexpected tok_emb shape {tok_emb.shape}"
    assert pos_emb.shape == (448, D_MODEL), f"Unexpected pos_emb shape {pos_emb.shape}"
    (out_dir / "decoder_token_embeddings.bin").write_bytes(np.ascontiguousarray(tok_emb).tobytes())
    (out_dir / "decoder_pos_embeddings.bin").write_bytes(np.ascontiguousarray(pos_emb).tobytes())
    print(f"Exported FP16 decoder embeddings ({tok_emb.nbytes/1e6:.1f} MB + {pos_emb.nbytes/1e6:.2f} MB)", flush=True)


def build_encoder_v2(raw: dict[str, mx.array], out_dir: pathlib.Path, dec_layers: int = DEC_LAYERS) -> None:
    t0 = time.perf_counter()
    print(f"Tracing & converting AudioEncoder_v2 (32L fused QKV + {dec_layers}L fused CrossKV, INT8)...", flush=True)
    enc = WhisperAudioEncoderV2(raw, dec_layers=dec_layers).eval()
    ex_mel = torch.zeros(1, 128, 1, 3000)
    with torch.no_grad():
        traced = torch.jit.trace(enc, (ex_mel,))

    qcfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=600_000,  # Keep frontend conv1 in pure FP16 for maximum acoustic fidelity
        )
    )
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType("melspectrogram_features", (1, 128, 1, 3000), dtype=np.float16)],
        outputs=[
            ct.TensorType("cross_k", dtype=np.float16),
            ct.TensorType("cross_v", dtype=np.float16),
        ],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    mlmodel_q = ct.optimize.coreml.linear_quantize_weights(mlmodel, qcfg)
    pkg = out_dir / "AudioEncoder_v2.mlpackage"
    if pkg.exists():
        shutil.rmtree(pkg)
    mlmodel_q.save(str(pkg))

    dst_mlc = out_dir / "AudioEncoder_v2.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(pkg)
    print(f"Built AudioEncoder_v2.mlmodelc in {time.perf_counter() - t0:.1f}s", flush=True)


def build_decoder_v2(
    raw: dict[str, mx.array],
    out_dir: pathlib.Path,
    dec_layers: int = DEC_LAYERS,
    verify_t: int = 0,
    stacked_state: bool = False,
) -> None:
    t0 = time.perf_counter()
    fn_desc = f"decode T=1 + prefill T={PREFILL_T}" + (f" + verify T={verify_t}" if verify_t > 1 else "")
    state_desc = "2x stacked" if stacked_state else f"{2 * dec_layers}x per-layer"
    print(f"Tracing & converting TextDecoder_v2 ({dec_layers}L MLState [{state_desc}] multi-fn {fn_desc}, INT8)...", flush=True)
    qcfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=600_000,  # Keep small ops/norms in FP16
        )
    )
    if stacked_state:
        states = [
            ct.StateType(
                wrapped_type=ct.TensorType(shape=(dec_layers, N_HEADS, MAX_DEC_SEQ, HEAD_DIM), dtype=np.float16),
                name=f"self_{c}",
            )
            for c in ("k", "v")
        ]
    else:
        states = [
            ct.StateType(
                wrapped_type=ct.TensorType(shape=(1, N_HEADS, MAX_DEC_SEQ, HEAD_DIM), dtype=np.float16),
                name=f"self_{c}_{j}",
            )
            for j in range(dec_layers)
            for c in ("k", "v")
        ]
    specs: list[tuple[str, int, bool]] = [
        ("decode", 1, False),
        ("prefill", PREFILL_T, False),
    ]
    if verify_t > 1:
        specs.append(("verify", verify_t, True))

    paths: dict[str, str] = {}
    for fn_name, T, all_logits in specs:
        dec = WhisperTextDecoderV2(
            raw,
            seq_len=T,
            dec_layers=dec_layers,
            all_logits=all_logits,
            stacked_state=stacked_state,
        ).eval()
        ex = (
            torch.zeros(1, T, D_MODEL),
            torch.zeros(dec_layers, N_HEADS, HEAD_DIM, AUDIO_FRAMES),
            torch.zeros(dec_layers, N_HEADS, AUDIO_FRAMES, HEAD_DIM),
            torch.zeros(1, 1, T, MAX_DEC_SEQ),
            torch.zeros(1, 1, MAX_DEC_SEQ, T),
        )
        with torch.no_grad():
            traced = torch.jit.trace(dec, ex)
        m = ct.convert(
            traced,
            inputs=[
                ct.TensorType("input_embeds", (1, T, D_MODEL), dtype=np.float16),
                ct.TensorType("cross_k", (dec_layers, N_HEADS, HEAD_DIM, AUDIO_FRAMES), dtype=np.float16),
                ct.TensorType("cross_v", (dec_layers, N_HEADS, AUDIO_FRAMES, HEAD_DIM), dtype=np.float16),
                ct.TensorType("attention_mask", (1, 1, T, MAX_DEC_SEQ), dtype=np.float16),
                ct.TensorType("write_mask", (1, 1, MAX_DEC_SEQ, T), dtype=np.float16),
            ],
            outputs=[ct.TensorType("logits", dtype=np.float16)],
            states=states,
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            skip_model_load=True,
        )
        p = str(out_dir / f"tmp_TextDecoder_v2_{fn_name}_{T}.mlpackage")
        if pathlib.Path(p).exists():
            shutil.rmtree(p)
        ct.optimize.coreml.linear_quantize_weights(m, qcfg).save(p)
        paths[fn_name] = p

    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name in paths:
        desc.add_function(paths[fn_name], src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = "decode"
    merged = out_dir / "TextDecoder_v2.mlpackage"
    if merged.exists():
        shutil.rmtree(merged)
    ct.utils.save_multifunction(desc, str(merged))
    for p in paths.values():
        shutil.rmtree(p)

    dst_mlc = out_dir / "TextDecoder_v2.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(merged), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(merged)
    print(f"Built TextDecoder_v2.mlmodelc in {time.perf_counter() - t0:.1f}s", flush=True)


class WhisperCrossKVProjectorV2(nn.Module):
    """Fused 4-layer Cross-Attention K/V projector operating at T=1500 (AI=3,000 OP/byte, strictly compute-bound)."""

    def __init__(self, raw: dict[str, mx.array]):
        super().__init__()
        self.cross_kv_projs = nn.ModuleList()
        for j in range(DEC_LAYERS):
            p = f"decoder.blocks.{j}.cross_attn"
            wk = make_w(raw, f"{p}.key.weight")
            wv = make_w(raw, f"{p}.value.weight")
            bk = torch.zeros(D_MODEL, dtype=torch.float32)
            bv = make_w(raw, f"{p}.value.bias")
            self.cross_kv_projs.append(conv1x1(torch.cat([wk, wv], dim=0), torch.cat([bk, bv], dim=0)))

    def forward(self, encoder_output_embeds: torch.Tensor):
        ck_list = []
        cv_list = []
        for proj in self.cross_kv_projs:
            k, v = torch.split(proj(encoder_output_embeds), [D_MODEL, D_MODEL], dim=1)
            ck_list.append(k.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES))
            cv_list.append(v.reshape(1, N_HEADS, HEAD_DIM, AUDIO_FRAMES).transpose(2, 3))
        return torch.cat(ck_list, dim=0), torch.cat(cv_list, dim=0)


def build_cross_kv_v2(raw: dict[str, mx.array], out_dir: pathlib.Path) -> None:
    t0 = time.perf_counter()
    print("Tracing & converting CrossKVProjector_v2 (4L fused Cross-KV, T=1500 compute-bound INT8)...", flush=True)
    mod = WhisperCrossKVProjectorV2(raw).eval()
    ex = torch.zeros(1, D_MODEL, 1, AUDIO_FRAMES)
    with torch.no_grad():
        traced = torch.jit.trace(mod, (ex,))
    qcfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    )
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType("encoder_output_embeds", (1, D_MODEL, 1, AUDIO_FRAMES), dtype=np.float16)],
        outputs=[
            ct.TensorType("cross_k", dtype=np.float16),
            ct.TensorType("cross_v", dtype=np.float16),
        ],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    mlmodel_q = ct.optimize.coreml.linear_quantize_weights(mlmodel, qcfg)
    pkg = out_dir / "CrossKVProjector_v2.mlpackage"
    if pkg.exists():
        shutil.rmtree(pkg)
    mlmodel_q.save(str(pkg))
    dst_mlc = out_dir / "CrossKVProjector_v2.mlmodelc"
    if dst_mlc.exists():
        shutil.rmtree(dst_mlc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(out_dir)], check=True, capture_output=True)
    shutil.rmtree(pkg)
    print(f"Built CrossKVProjector_v2.mlmodelc in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["large-v3-turbo", "large-v3"], default="large-v3-turbo")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--verify-t", type=int, default=None, help="Parallel verify batch size (default: 8 for large-v3, 0 for turbo)")
    ap.add_argument("--encoder-only", action="store_true")
    ap.add_argument("--decoder-only", action="store_true")
    ap.add_argument("--cross-kv-only", action="store_true")
    args = ap.parse_args()

    is_large = args.variant == "large-v3"
    dec_layers = 32 if is_large else DEC_LAYERS
    stacked_state = dec_layers > 4
    verify_t = args.verify_t if args.verify_t is not None else (8 if is_large else 0)
    out_dir = args.out_dir or (DEFAULT_LARGE_OUT_DIR if is_large else DEFAULT_OUT_DIR)
    snap_root = WHISPER_LARGE_SNAP_ROOT if is_large else WHISPER_TURBO_SNAP_ROOT
    weight_file = "weights.npz" if is_large else "weights.safetensors"

    snaps = sorted(snap_root.iterdir())
    assert snaps, f"Missing Whisper {args.variant} snapshot under {snap_root}"
    st_path = snaps[0] / weight_file
    print(f"Loading Whisper {args.variant} ({dec_layers}L dec, stacked={stacked_state}, verify_t={verify_t}) weights from {st_path}...", flush=True)
    raw = mx.load(str(st_path))

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cross_kv_only:
        assert not is_large, "--cross-kv-only is only for turbo"
        build_cross_kv_v2(raw, out_dir)
        return
    export_embeddings(raw, out_dir)
    if not args.decoder_only:
        build_encoder_v2(raw, out_dir, dec_layers=dec_layers)
        if not is_large:
            build_cross_kv_v2(raw, out_dir)
    if not args.encoder_only:
        build_decoder_v2(raw, out_dir, dec_layers=dec_layers, verify_t=verify_t, stacked_state=stacked_state)

    meta = {
        "v2_schema": 1,
        "variant": args.variant,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "enc_layers": ENC_LAYERS,
        "dec_layers": dec_layers,
        "stacked_state": stacked_state,
        "audio_frames": AUDIO_FRAMES,
        "vocab_size": VOCAB_SIZE,
        "max_dec_seq": MAX_DEC_SEQ,
        "prefill_t": PREFILL_T,
        "verify_t": verify_t,
    }
    (out_dir / "v2_config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done! V2 compute-bound ANE Whisper ({args.variant}) bundle ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
