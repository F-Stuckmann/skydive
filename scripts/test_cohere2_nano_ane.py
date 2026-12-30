#!/usr/bin/env python3
"""Edge-case unit tests for scripts/build_cohere2_nano_ane.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cohere2_nano_ane as b  # noqa: E402


def test_fold_batchnorm_into_conv1d_exact_parity() -> None:
    torch.manual_seed(42)
    conv = nn.Conv1d(8, 8, kernel_size=9, padding=4, groups=8, bias=True)
    bn = nn.BatchNorm1d(8, eps=1e-5)
    bn.running_mean.copy_(torch.randn(8))
    bn.running_var.copy_(torch.rand(8) + 0.05)
    bn.weight.data.copy_(torch.randn(8))
    bn.bias.data.copy_(torch.randn(8))
    conv.eval()
    bn.eval()

    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        ref = bn(conv(x))
        fw, fb = b.fold_batchnorm_into_conv1d(
            conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var, eps=1e-5
        )
        got = nn.functional.conv1d(x, fw, fb, padding=4, groups=8)
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-4)

    # Edge case: zero variance + None bias must stay finite
    fw2, fb2 = b.fold_batchnorm_into_conv1d(
        conv.weight, None, torch.ones(8), torch.zeros(8), torch.zeros(8), torch.zeros(8), eps=1e-5
    )
    assert torch.isfinite(fw2).all() and torch.isfinite(fb2).all()


def test_fold_bridge_into_cross_kv_exact_parity() -> None:
    torch.manual_seed(7)
    bridge = torch.randn(1024, 768) * 0.05
    kw = torch.randn(1024, 1024) * 0.05
    vw = torch.randn(1024, 1024) * 0.05
    x = torch.randn(5, 768)
    fk, fv = b.fold_bridge_into_cross_kv(bridge, kw, vw)
    ref_k = (x @ bridge.T) @ kw.T
    ref_v = (x @ bridge.T) @ vw.T
    assert torch.allclose(x @ fk.T, ref_k, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x @ fv.T, ref_v, atol=1e-4, rtol=1e-4)


def test_rmsnorm_nchw_and_head_fp16_safe() -> None:
    w = torch.randn(16)
    rn_nchw = b.RMSNormNCHW(w)
    rn_head = b.HeadRMSNorm(w)

    # Normal activations match reference RMSNorm
    x = torch.randn(1, 16, 1, 10)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 2.44e-10) * w.view(1, 16, 1, 1)
    assert torch.allclose(rn_nchw(x), ref, atol=1e-3, rtol=1e-3)

    # Large activations (would overflow FP16 if unscaled) stay finite
    x_big = torch.full((1, 2, 4, 16), 1000.0)
    out_big = rn_head(x_big)
    assert torch.isfinite(out_big).all()

    # Zero tensor stays finite (no NaN)
    x_zero = torch.zeros(1, 16, 1, 4)
    assert torch.isfinite(rn_nchw(x_zero)).all()

    # Tiny activations stay finite
    x_tiny = torch.full((1, 16, 1, 4), 1e-6)
    assert torch.isfinite(rn_nchw(x_tiny)).all()


def test_select_encoder_bucket_boundaries() -> None:
    assert b.select_encoder_bucket(0)[0] == "encode_10s"
    assert b.select_encoder_bucket(1)[0] == "encode_10s"
    assert b.select_encoder_bucket(1024)[0] == "encode_10s"
    assert b.select_encoder_bucket(1025)[0] == "encode_20s"
    assert b.select_encoder_bucket(2048)[0] == "encode_20s"
    assert b.select_encoder_bucket(2049)[0] == "encode_35s"
    assert b.select_encoder_bucket(3520)[0] == "encode_35s"
    assert b.select_encoder_bucket(9999)[0] == "encode_35s"


@pytest.mark.parametrize("valid", [0, 1, 7, 8, 9, 100, 1024])
def test_build_subsampling_masks_boundaries(valid: int) -> None:
    masks = b.build_subsampling_masks(valid, 1024)
    assert masks["sub_mask_0"].shape == (1, 1, 1024, 1)
    assert masks["sub_mask_1"].shape == (1, 1, 512, 1)
    assert masks["sub_mask_2"].shape == (1, 1, 256, 1)
    assert masks["enc_valid_mask"].shape == (1, 1, 1, 128)
    assert masks["enc_attn_bias"].shape == (1, 1, 1, 128)
    assert int(masks["sub_mask_0"].sum()) == valid
    l1 = b.conv_out_len(valid)
    l2 = b.conv_out_len(l1)
    l3 = b.conv_out_len(l2)
    assert int(masks["valid_enc_frames"]) == l3
    assert int(masks["enc_valid_mask"].sum()) == l3
    # Valid slots have 0 bias, padded slots have -1e4
    if l3 > 0:
        assert float(masks["enc_attn_bias"][0, 0, 0, :l3].max()) == 0.0
    if l3 < 128:
        assert float(masks["enc_attn_bias"][0, 0, 0, l3:].max()) == pytest.approx(-1e4)


def test_valid_mel_frame_count_excludes_trailing_false() -> None:
    mask = np.array([[True, True, True, False, False]])
    assert b.valid_mel_frame_count(5, mask, max_mel_frames=3520) == 3
    assert b.valid_mel_frame_count(199, np.array([[1] * 198 + [0]])) == 198
    assert b.valid_mel_frame_count(5000, None, max_mel_frames=3520) == 3520
    assert b.valid_mel_frame_count(100, np.zeros((1, 100), dtype=bool)) == 0
    assert b.valid_mel_frame_count(10, None, max_mel_frames=3520) == 10


def test_reorder_beam_kv_duplicates_and_swaps() -> None:
    kv = np.arange(4 * 2 * 3 * 5 * 2, dtype=np.float16).reshape(4, 2, 3, 5, 2)
    reordered = b.reorder_beam_kv(kv, [2, 2, 0, 3])
    assert reordered.shape == kv.shape
    assert np.array_equal(reordered[0], kv[2])
    assert np.array_equal(reordered[1], kv[2])
    assert np.array_equal(reordered[2], kv[0])
    assert np.array_equal(reordered[3], kv[3])
