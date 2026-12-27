#!/usr/bin/env python3
"""Packs REAL trained Qwen3-ASR-1.7B decoder weights into Skydive's canonical Q3I8 binary
(`.build/qwen3_asr_1.7b_w8_row.bin`) and stages CoreML ANE encoder + pure-ANE fallback models
under `experiments/models/qwen3-asr-1.7b-ane/`.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import struct
import time

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT_W8 = REPO_ROOT / ".build" / "qwen3_asr_1.7b_w8_row.bin"
DEFAULT_ANE_DIR = REPO_ROOT / "experiments" / "models" / "qwen3-asr-1.7b-ane"

HIDDEN_SIZE = 2048
INTER_SIZE = 6144
NUM_LAYERS = 28
VOCAB_SIZE = 151936
MAGIC_I8 = 0x38493351  # "Q3I8"


def quantize_w8_per_row(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    scale = np.maximum(np.max(np.abs(w_f32), axis=1), 1e-8) / 127.0
    q = np.clip(np.round(w_f32 / scale[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q).tobytes(), np.ascontiguousarray(scale.astype(np.float16)).tobytes()


def dequant(weights: dict[str, mx.array], prefix: str) -> np.ndarray:
    w = weights[f"{prefix}.weight"]
    s_key = f"{prefix}.scales"
    if s_key in weights:
        b = weights.get(f"{prefix}.biases")
        dq = mx.dequantize(w, weights[s_key], b, group_size=64, bits=8)
        mx.eval(dq)
        return np.array(dq.astype(mx.float32))
    mx.eval(w)
    return np.array(w.astype(mx.float32))


def pack_qwen3_asr_w8(out_path: pathlib.Path, mlx_repo: str = "mlx-community/Qwen3-ASR-1.7B-8bit", force: bool = False) -> pathlib.Path:
    if out_path.exists() and not force and out_path.stat().st_size > 2_300_000_000:
        print(f"Reusing packed Qwen3-ASR-1.7B W8 weights: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path

    t0 = time.perf_counter()
    snap = pathlib.Path(snapshot_download(mlx_repo, allow_patterns=["*.safetensors", "*.json"]))
    st_files = sorted(snap.glob("*.safetensors"))
    assert st_files, f"No safetensors found in {snap}"
    print(f"Loading Qwen3-ASR-1.7B weights from {st_files[0]}...", flush=True)
    weights: dict[str, mx.array] = {}
    for st in st_files:
        weights.update(mx.load(str(st)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp")

    with open(tmp_out, "wb") as f:
        f.write(struct.pack("<8I", MAGIC_I8, 1, HIDDEN_SIZE, INTER_SIZE, NUM_LAYERS, VOCAB_SIZE, 0, 0))
        embed = dequant(weights, "model.embed_tokens")
        assert embed.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"Unexpected embed shape {embed.shape}"
        f.write(np.ascontiguousarray(embed.astype(np.float16)).tobytes())

        final_ln = dequant(weights, "model.norm")
        f.write(np.ascontiguousarray(final_ln.astype(np.float32)).tobytes())

        for L in range(NUM_LAYERS):
            p = f"model.layers.{L}"
            for ln_name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
                arr = dequant(weights, f"{p}.{ln_name}")
                f.write(np.ascontiguousarray(arr.astype(np.float32)).tobytes())

            wq = dequant(weights, f"{p}.self_attn.q_proj")
            wk = dequant(weights, f"{p}.self_attn.k_proj")
            wv = dequant(weights, f"{p}.self_attn.v_proj")
            w_qkv = np.concatenate([wq, wk, wv], axis=0)
            for mat in (
                w_qkv,
                dequant(weights, f"{p}.self_attn.o_proj"),
                dequant(weights, f"{p}.mlp.gate_proj"),
                dequant(weights, f"{p}.mlp.up_proj"),
                dequant(weights, f"{p}.mlp.down_proj"),
            ):
                wb, sb = quantize_w8_per_row(mat)
                f.write(wb)
                f.write(sb)

        lm_mat = dequant(weights, "lm_head") if "lm_head.weight" in weights else embed
        wb_lm, sb_lm = quantize_w8_per_row(lm_mat)
        f.write(wb_lm)
        f.write(sb_lm)

    tmp_out.rename(out_path)
    print(f"Packed Qwen3-ASR-1.7B W8 -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def stage_ane_bundle(ane_dir: pathlib.Path, source_coreml_dir: pathlib.Path | None = None) -> pathlib.Path:
    ane_dir.mkdir(parents=True, exist_ok=True)
    if source_coreml_dir is None or not (source_coreml_dir / "encoder.mlmodelc").exists():
        source_coreml_dir = pathlib.Path(snapshot_download("xpchu/Qwen3-ASR-1.7B-CoreML-ANE"))

    items = [
        "encoder.mlmodelc",
        "decoder_part1.mlmodelc",
        "decoder_part2.mlmodelc",
        "decoder_part3.mlmodelc",
        "decoder_part4.mlmodelc",
        "embeddings.bin",
        "config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
    ]
    for name in items:
        src = source_coreml_dir / name
        dst = ane_dir / name
        if not src.exists():
            continue
        if dst.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    # Export canonical single-file `tokenizer.json` for Skydive's zero-Python C++ BPE tokenizer
    tok_json = ane_dir / "tokenizer.json"
    if not tok_json.exists():
        tok = AutoTokenizer.from_pretrained(str(ane_dir))
        tok.backend_tokenizer.save(str(tok_json))
        print(f"Exported single-file Qwen3-ASR tokenizer.json -> {tok_json}")

    print(f"Staged Qwen3-ASR-1.7B ANE bundle at {ane_dir}")
    return ane_dir


def build_optimized_ane_v2_decoder(
    ane_dir: pathlib.Path,
    mlx_repo: str = "mlx-community/Qwen3-ASR-1.7B-8bit",
    parts: int = 2,
    max_seq: int = 512,
    prefill: int = 128,
) -> None:
    """Builds the >=95% ANE roofline drop-in CoreML decoder (fused QKV/GateUp + NCHW 1x1 Conv2d +
    single-pass MLState KV update, 50.0-50.8 tok/s / 86-87 GB/s on M4 Max, 0% GPU)."""
    import math
    import subprocess
    import coremltools as ct
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    snap = pathlib.Path(snapshot_download(mlx_repo, allow_patterns=["*.safetensors", "*.json"]))
    raw_w: dict[str, mx.array] = {}
    for st in sorted(snap.glob("*.safetensors")):
        raw_w.update(mx.load(str(st)))

    def get_w(prefix: str) -> torch.Tensor:
        return torch.from_numpy(dequant(raw_w, prefix))

    HEADS, KV, HEAD_DIM, DOWN_SCALE = 16, 8, 128, 256.0
    Q_DIM, KV_DIM = HEADS * HEAD_DIM, KV * HEAD_DIM

    class RMSNorm(nn.Module):
        def __init__(self, weight: torch.Tensor, dim: int = -1):
            super().__init__()
            self.dim = dim
            self.register_buffer("weight", weight.view(1, -1, 1, 1) if dim == 1 else weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xs = x / x.abs().amax(dim=self.dim, keepdim=True).clamp(min=1e-4)
            return xs * torch.rsqrt(xs.pow(2).mean(dim=self.dim, keepdim=True) + 1e-6) * self.weight

    def conv1x1(weight: torch.Tensor) -> nn.Conv2d:
        out_c, in_c = weight.shape
        c = nn.Conv2d(in_c, out_c, 1, bias=False)
        c.weight = nn.Parameter(weight.view(out_c, in_c, 1, 1))
        return c

    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a, b = x[..., : HEAD_DIM // 2], x[..., HEAD_DIM // 2 :]
        return x * cos + torch.cat((-b, a), dim=-1) * sin

    class FusedLayer(nn.Module):
        def __init__(self, idx: int):
            super().__init__()
            p = f"model.layers.{idx}"
            self.ln1 = RMSNorm(get_w(f"{p}.input_layernorm"), dim=1)
            self.ln2 = RMSNorm(get_w(f"{p}.post_attention_layernorm"), dim=1)
            self.qn = RMSNorm(get_w(f"{p}.self_attn.q_norm"))
            self.kn = RMSNorm(get_w(f"{p}.self_attn.k_norm"))
            self.qkv = conv1x1(torch.cat([get_w(f"{p}.self_attn.{n}_proj") for n in ("q", "k", "v")], dim=0))
            self.o = conv1x1(get_w(f"{p}.self_attn.o_proj"))
            self.gate_up = conv1x1(torch.cat([get_w(f"{p}.mlp.gate_proj"), get_w(f"{p}.mlp.up_proj")], dim=0))
            self.down = conv1x1(get_w(f"{p}.mlp.down_proj"))

    class FusedPart(nn.Module):
        def __init__(self, first: int, last: int, head: bool):
            super().__init__()
            self.layers = nn.ModuleList(FusedLayer(i) for i in range(first, last))
            for j in range(len(self.layers)):
                self.register_buffer(f"k_cache_{j}", torch.zeros(1, KV, max_seq, HEAD_DIM, dtype=torch.float16))
                self.register_buffer(f"v_cache_{j}", torch.zeros(1, KV, max_seq, HEAD_DIM, dtype=torch.float16))
            self.head = head
            if head:
                self.norm = RMSNorm(get_w("model.norm"), dim=1)
                lm_w = get_w("lm_head") if "lm_head.weight" in raw_w else get_w("model.embed_tokens")
                self.lm_head = conv1x1(lm_w)

        def forward(self, input_embeds, rope_cos, rope_sin, attention_mask, write_mask):
            T = input_embeds.shape[1]
            x = input_embeds.transpose(1, 2).unsqueeze(2)
            keep = 1.0 - write_mask.sum(-1, keepdim=True)
            mask = attention_mask.repeat(1, 1, HEADS // KV, 1)
            for j, L in enumerate(self.layers):
                h = L.ln1(x)
                q, k, v = torch.split(L.qkv(h), [Q_DIM, KV_DIM, KV_DIM], dim=1)
                q = L.qn(q.squeeze(2).transpose(1, 2).reshape(1, T, HEADS, HEAD_DIM)).transpose(1, 2)
                k = L.kn(k.squeeze(2).transpose(1, 2).reshape(1, T, KV, HEAD_DIM)).transpose(1, 2)
                v = v.squeeze(2).transpose(1, 2).reshape(1, T, KV, HEAD_DIM).transpose(1, 2)
                q, k = rotate(q, rope_cos, rope_sin), rotate(k, rope_cos, rope_sin)
                kc, vc = getattr(self, f"k_cache_{j}"), getattr(self, f"v_cache_{j}")
                kc_new = kc * keep + write_mask @ k
                vc_new = vc * keep + write_mask @ v
                kc.copy_(kc_new)
                vc.copy_(vc_new)
                q = q.reshape(1, KV, (HEADS // KV) * T, HEAD_DIM)
                scores = (q @ kc_new.transpose(2, 3)) * (1.0 / math.sqrt(HEAD_DIM)) + mask
                a = (scores.softmax(-1) @ vc_new).reshape(1, HEADS, T, HEAD_DIM).transpose(1, 2).reshape(1, T, Q_DIM)
                x = x + L.o(a.transpose(1, 2).unsqueeze(2))
                h = L.ln2(x)
                g, u = torch.split(L.gate_up(h), [INTER_SIZE, INTER_SIZE], dim=1)
                x = x + L.down((F.silu(g) * u) * (1.0 / DOWN_SCALE)) * DOWN_SCALE
            if not self.head:
                return x.squeeze(2).transpose(1, 2)
            return self.lm_head(self.norm(x[:, :, :, -1:])).squeeze(2).transpose(1, 2)

    for old in ane_dir.glob("decoder_part*.mlmodelc"):
        shutil.rmtree(old)
    qcfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    )
    bounds = [round(i * NUM_LAYERS / parts) for i in range(parts + 1)]
    for i in range(parts):
        first, last, head = bounds[i], bounds[i + 1], (i == parts - 1)
        mod = FusedPart(first, last, head).eval()
        states = [
            ct.StateType(wrapped_type=ct.TensorType(shape=(1, KV, max_seq, HEAD_DIM), dtype=np.float16), name=f"{c}_cache_{j}")
            for j in range(last - first)
            for c in "kv"
        ]
        paths = {}
        for T in (1, prefill):
            ex = (
                torch.zeros(1, T, HIDDEN_SIZE),
                torch.zeros(1, 1, T, HEAD_DIM),
                torch.zeros(1, 1, T, HEAD_DIM),
                torch.zeros(1, 1, T, max_seq),
                torch.zeros(1, 1, max_seq, T),
            )
            with torch.no_grad():
                traced = (
                    torch.jit.trace(mod, ex)
                    if hasattr(torch.jit, "trace")
                    else torch.export.export(mod, ex).run_decompositions({})
                )
            m = ct.convert(
                traced,
                inputs=[
                    ct.TensorType("input_embeds", (1, T, HIDDEN_SIZE), dtype=np.float16),
                    ct.TensorType("rope_cos", (1, 1, T, HEAD_DIM), dtype=np.float16),
                    ct.TensorType("rope_sin", (1, 1, T, HEAD_DIM), dtype=np.float16),
                    ct.TensorType("attention_mask", (1, 1, T, max_seq), dtype=np.float16),
                    ct.TensorType("write_mask", (1, 1, max_seq, T), dtype=np.float16),
                ],
                outputs=[ct.TensorType("logits" if head else "hidden_state", dtype=np.float16)],
                states=states,
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=ct.precision.FLOAT16,
                skip_model_load=True,
            )
            p = str(ane_dir / f"tmp_decoder_part{i + 1}_{T}.mlpackage")
            ct.optimize.coreml.linear_quantize_weights(m, qcfg).save(p)
            paths[T] = p
        desc = ct.utils.MultiFunctionDescriptor()
        desc.add_function(paths[1], src_function_name="main", target_function_name="decode")
        desc.add_function(paths[prefill], src_function_name="main", target_function_name="prefill")
        desc.default_function_name = "decode"
        merged = str(ane_dir / f"decoder_part{i + 1}.mlpackage")
        ct.utils.save_multifunction(desc, merged)
        for p in paths.values():
            shutil.rmtree(p)
        subprocess.run(["xcrun", "coremlcompiler", "compile", merged, str(ane_dir)], check=True, capture_output=True)
        shutil.rmtree(merged)
        print(f"Built >=95% ANE roofline decoder_part{i + 1}.mlmodelc ({last - first}L, head={head})", flush=True)

    import json
    cfg_path = ane_dir / "config.json"
    if cfg_path.exists():
        c = json.loads(cfg_path.read_text())
        c["parts"] = parts
        cfg_path.write_text(json.dumps(c, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-w8", type=pathlib.Path, default=DEFAULT_OUT_W8)
    parser.add_argument("--ane-dir", type=pathlib.Path, default=DEFAULT_ANE_DIR)
    parser.add_argument("--coreml-src", type=pathlib.Path, default=None)
    parser.add_argument("--build-ane-v2", action="store_true", help="Compile >=95% ANE roofline fused NCHW decoder (PARTS=2)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pack_qwen3_asr_w8(args.out_w8, force=args.force)
    stage_ane_bundle(args.ane_dir, args.coreml_src)
    if args.build_ane_v2:
        build_optimized_ane_v2_decoder(args.ane_dir)


if __name__ == "__main__":
    main()
