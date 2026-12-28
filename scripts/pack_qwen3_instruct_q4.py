#!/usr/bin/env python3
"""Repacks MLX 4-bit group_size=64 `experiments/models/qwen3-1.7b-4bit/model.safetensors`
into `.build/qwen3_base_instruct_q4_g64.bin` (`MAGIC_Q4 = "Q3Q4"`) for `qwen3_metal_single_encoder`.

Losslessly preserves MLX's exact 4-bit quantized weights, scales, and biases (converting only
the nibble packing order from MLX U32[N, K/8] to Metal's 32-element half-byte interleaved layout
and BF16 scales/biases to FP16). Dequantizes `embed_tokens` to FP16 and layer norms to FP32.
"""

from __future__ import annotations

import json
import pathlib
import struct
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_SAFETENSORS = REPO_ROOT / "experiments" / "models" / "qwen3-1.7b-4bit" / "model.safetensors"
DST_BIN = REPO_ROOT / ".build" / "qwen3_base_instruct_q4_g64.bin"

MAGIC_Q4 = 0x34513351
HIDDEN_SIZE = 2048
INTER_SIZE = 6144
NUM_LAYERS = 28
VOCAB_SIZE = 151936
GROUP_SIZE = 64


def load_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        return header, 8 + header_len


def read_bf16_as_f32(f, header: dict, data_off: int, name: str) -> np.ndarray:
    meta = header[name]
    assert meta["dtype"] == "BF16", f"Expected BF16 for {name}, got {meta['dtype']}"
    s0, s1 = meta["data_offsets"]
    f.seek(data_off + s0)
    raw = np.frombuffer(f.read(s1 - s0), dtype=np.uint16)
    f32 = (raw.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(meta["shape"])


def read_u32(f, header: dict, data_off: int, name: str) -> np.ndarray:
    meta = header[name]
    assert meta["dtype"] == "U32", f"Expected U32 for {name}, got {meta['dtype']}"
    s0, s1 = meta["data_offsets"]
    f.seek(data_off + s0)
    raw = np.frombuffer(f.read(s1 - s0), dtype=np.uint32)
    return raw.reshape(meta["shape"])


def unpack_mlx_u32_to_nibbles(w_u32: np.ndarray) -> np.ndarray:
    """Unpacks MLX U32 [N, K/8] little-endian 4-bit weights to uint8 [N, K] values in 0..15."""
    n, k8 = w_u32.shape
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((w_u32[:, :, None] >> shifts[None, None, :]) & 0xF).astype(np.uint8)
    return nibbles.reshape(n, k8 * 8)


def repack_q4_g64_bytes(
    q_nibbles: np.ndarray,
    scales_f32: np.ndarray,
    biases_f32: np.ndarray,
) -> tuple[bytes, bytes]:
    n, k = q_nibbles.shape
    assert k % GROUP_SIZE == 0, f"K={k} must be divisible by {GROUP_SIZE}"
    assert scales_f32.shape == (n, k // GROUP_SIZE)
    assert biases_f32.shape == (n, k // GROUP_SIZE)
    q32 = q_nibbles.reshape(n, k // 32, 2, 16)
    packed = (q32[:, :, 0, :] | (q32[:, :, 1, :] << 4)).astype(np.uint8)
    sb = np.stack([scales_f32.astype(np.float16), biases_f32.astype(np.float16)], axis=-1)
    return np.ascontiguousarray(packed).tobytes(), np.ascontiguousarray(sb).tobytes()


def dequantize_mlx_q4(q_nibbles: np.ndarray, scales_f32: np.ndarray, biases_f32: np.ndarray) -> np.ndarray:
    n, k = q_nibbles.shape
    g = q_nibbles.reshape(n, k // GROUP_SIZE, GROUP_SIZE).astype(np.float32)
    deq = g * scales_f32[..., None] + biases_f32[..., None]
    return deq.reshape(n, k)


def main() -> None:
    t0 = time.perf_counter()
    print(f"Repacking {SRC_SAFETENSORS} -> {DST_BIN}...", flush=True)
    header, data_off = load_safetensors_header(SRC_SAFETENSORS)
    DST_BIN.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = DST_BIN.with_suffix(".tmp")

    with open(SRC_SAFETENSORS, "rb") as src, open(tmp_out, "wb") as dst:
        dst.write(struct.pack("<8I", MAGIC_Q4, 1, HIDDEN_SIZE, INTER_SIZE, NUM_LAYERS, VOCAB_SIZE, GROUP_SIZE, 0))

        # 1. Embeddings (dequantized to FP16 [VOCAB_SIZE, HIDDEN_SIZE])
        emb_q = unpack_mlx_u32_to_nibbles(read_u32(src, header, data_off, "model.embed_tokens.weight"))
        emb_s = read_bf16_as_f32(src, header, data_off, "model.embed_tokens.scales")
        emb_b = read_bf16_as_f32(src, header, data_off, "model.embed_tokens.biases")
        emb_f16 = dequantize_mlx_q4(emb_q, emb_s, emb_b).astype(np.float16)
        dst.write(np.ascontiguousarray(emb_f16).tobytes())

        # 2. Final LayerNorm (FP32)
        final_ln = read_bf16_as_f32(src, header, data_off, "model.norm.weight")
        dst.write(np.ascontiguousarray(final_ln).tobytes())

        def read_qsb(prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            q = unpack_mlx_u32_to_nibbles(read_u32(src, header, data_off, f"{prefix}.weight"))
            s = read_bf16_as_f32(src, header, data_off, f"{prefix}.scales")
            b = read_bf16_as_f32(src, header, data_off, f"{prefix}.biases")
            return q, s, b

        # 3. 28 Transformer layers
        for layer_idx in range(NUM_LAYERS):
            p = f"model.layers.{layer_idx}"
            for ln_name in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ):
                ln = read_bf16_as_f32(src, header, data_off, f"{p}.{ln_name}")
                dst.write(np.ascontiguousarray(ln).tobytes())

            qq, qs, qb = read_qsb(f"{p}.self_attn.q_proj")
            kq, ks, kb = read_qsb(f"{p}.self_attn.k_proj")
            vq, vs, vb = read_qsb(f"{p}.self_attn.v_proj")
            qkv_q = np.concatenate([qq, kq, vq], axis=0)
            qkv_s = np.concatenate([qs, ks, vs], axis=0)
            qkv_b = np.concatenate([qb, kb, vb], axis=0)

            for q_mat, s_mat, b_mat in (
                (qkv_q, qkv_s, qkv_b),
                read_qsb(f"{p}.self_attn.o_proj"),
                read_qsb(f"{p}.mlp.gate_proj"),
                read_qsb(f"{p}.mlp.up_proj"),
                read_qsb(f"{p}.mlp.down_proj"),
            ):
                wb, sb = repack_q4_g64_bytes(q_mat, s_mat, b_mat)
                dst.write(wb)
                dst.write(sb)

        # 4. LM Head (tied to embed_tokens if absent)
        if "lm_head.weight" in header:
            lm_q, lm_s, lm_b = read_qsb("lm_head")
        else:
            lm_q, lm_s, lm_b = emb_q, emb_s, emb_b
        wb_lm, sb_lm = repack_q4_g64_bytes(lm_q, lm_s, lm_b)
        dst.write(wb_lm)
        dst.write(sb_lm)

    tmp_out.rename(DST_BIN)
    print(f"Packed {DST_BIN.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
